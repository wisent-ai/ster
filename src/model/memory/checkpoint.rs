//! A checkpointed layer: its forward runs off the tape, and the backward pass
//! runs it again from the kept input (Chen et al., 2016,
//! https://arxiv.org/abs/1604.06174).
//!
//! The forward records the layer's tape only long enough to read which
//! trained tensors it reaches, then drops it and attaches the output to the
//! layer's input and to those tensors, flattened into one bundle, through
//! [`Recompute`]. Its backward runs the layer again from a copy of the cache
//! as the layer found it, walks back from the gradient it was handed, and
//! answers the input's gradient and the bundle's; the tape carries the
//! bundle's back to each trained tensor. Between the two, the pass keeps one
//! hidden state per layer.

use std::sync::Arc;

use candle_core::{
    CpuStorage, CudaStorage, CustomOp1, CustomOp2, D, DType, Layout, MetalStorage, Shape, Tensor,
    Var,
};

use crate::failures::{model::memory::CHECKPOINT_CROSSING, refuse_candle};

use super::super::{
    Cache, Mode,
    layer::{DecoderLayer, LayerInputs},
};
use super::{Stored, stored_cpu, stored_cuda, stored_metal};

/// `layer`'s forward over `hidden`, keeping only `hidden` for the backward
/// pass.
///
/// A layer that reaches no trained tensor, from an input that reaches
/// none, has no gradient to keep and runs as it is. One that does and that
/// leaves keys, values or a shortcut in the cache for a later layer is
/// refused (`checkpoint-crossing`): the later layer's gradient would reach
/// this layer through that tensor, past the kept input.
#[allow(clippy::too_many_arguments)]
pub(in crate::model) fn checkpointed(
    layer: &DecoderLayer,
    hidden: &Tensor,
    inputs: &LayerInputs<'_>,
    index_pos: usize,
    index: usize,
    cache: &mut Cache,
    mask: Option<&Tensor>,
    mode: Mode,
) -> candle_core::Result<Tensor> {
    let before = cache.clone();
    // The tape the layer records ends with this block.
    let (output, variables) = {
        let output = layer.forward(
            &hidden.detach(),
            inputs,
            index_pos,
            index,
            cache,
            mask,
            mode,
        )?;
        let variables: Vec<Tensor> = output
            .sorted_nodes()
            .into_iter()
            .filter(|node| node.is_variable())
            .cloned()
            .collect();
        (output.detach(), variables)
    };
    if !hidden.track_op() && variables.is_empty() {
        return Ok(output);
    }
    let left = match (&cache.shared[index], &cache.shortcut) {
        (Some(_), _) => Some("its keys and values"),
        (None, Some(_)) => Some("its shortcut experts' output"),
        (None, None) => None,
    };
    if let Some(left) = left {
        return Err(refuse_candle(
            &CHECKPOINT_CROSSING,
            &[("layer", &index.to_string()), ("left", left)],
        ));
    }
    let op = Recompute {
        stored: Stored::new(output),
        layer: layer.clone(),
        cache: before,
        embedded: inputs.embedded.clone(),
        per_layer: inputs.per_layer.clone(),
        mask: mask.cloned(),
        index_pos,
        index,
        mode,
        variables,
    };
    if op.variables.is_empty() {
        return hidden.apply_op1_arc(Arc::new(Box::new(op)));
    }
    let bundle = op
        .variables
        .iter()
        .map(|variable| variable.flatten_all()?.to_dtype(DType::F32))
        .collect::<candle_core::Result<Vec<_>>>()?;
    // One axis, every trained tensor flattened onto it.
    let bundle = Tensor::cat(&bundle, D::Minus1)?;
    hidden.apply_op2_arc(&bundle, Arc::new(Box::new(op)))
}

/// Everything one layer's forward read, kept to run it again.
struct Recompute {
    stored: Stored,
    layer: DecoderLayer,
    /// The cache as the layer found it.
    cache: Cache,
    embedded: Tensor,
    per_layer: Option<Tensor>,
    mask: Option<Tensor>,
    index_pos: usize,
    index: usize,
    mode: Mode,
    /// The trained tensors the layer reaches, in the bundle's order.
    variables: Vec<Tensor>,
}

impl Recompute {
    /// The gradients of the layer's input and of the bundle, given the
    /// gradient of its output: the layer run again from `hidden`, and the
    /// tape of that run walked back. Both are detached, so neither holds the
    /// rerun's tape alive past this call.
    fn gradients(
        &self,
        hidden: &Tensor,
        gradient: &Tensor,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let input = Var::from_tensor(&hidden.detach())?;
        let mut cache = self.cache.clone();
        let inputs = LayerInputs {
            embedded: &self.embedded,
            per_layer: self.per_layer.clone(),
        };
        let output = self.layer.forward(
            input.as_tensor(),
            &inputs,
            self.index_pos,
            self.index,
            &mut cache,
            self.mask.as_ref(),
            self.mode,
        )?;
        // `sum(output ∘ gradient)` walks back to exactly `gradient` at the
        // output, whatever its value.
        let grads = (output * gradient.detach())?.sum_all()?.backward()?;
        // fallback: a tensor the rerun's tape does not reach has a gradient
        // of zeros, which is what each `None` below stands in for.
        let hidden_grad = match grads.get(input.as_tensor()) {
            Some(grad) => grad.detach(),
            None => hidden.zeros_like()?,
        };
        let bundle = self
            .variables
            .iter()
            .map(|variable| match grads.get(variable) {
                Some(grad) => grad.flatten_all()?.to_dtype(DType::F32),
                None => Tensor::zeros(variable.elem_count(), DType::F32, variable.device()),
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let bundle = Tensor::cat(&bundle, D::Minus1)?.detach();
        Ok((hidden_grad, bundle))
    }
}

impl CustomOp1 for Recompute {
    fn name(&self) -> &'static str {
        "checkpointed-layer"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        stored_cpu(&self.stored)
    }

    fn cuda_fwd(&self, _: &CudaStorage, _: &Layout) -> candle_core::Result<(CudaStorage, Shape)> {
        stored_cuda(&self.stored)
    }

    fn metal_fwd(
        &self,
        _: &MetalStorage,
        _: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        stored_metal(&self.stored)
    }

    fn bwd(
        &self,
        hidden: &Tensor,
        _: &Tensor,
        gradient: &Tensor,
    ) -> candle_core::Result<Option<Tensor>> {
        Ok(Some(self.gradients(hidden, gradient)?.0))
    }
}

impl CustomOp2 for Recompute {
    fn name(&self) -> &'static str {
        "checkpointed-layer"
    }

    fn cpu_fwd(
        &self,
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
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        stored_cuda(&self.stored)
    }

    fn metal_fwd(
        &self,
        _: &MetalStorage,
        _: &Layout,
        _: &MetalStorage,
        _: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        stored_metal(&self.stored)
    }

    fn bwd(
        &self,
        hidden: &Tensor,
        _: &Tensor,
        _: &Tensor,
        gradient: &Tensor,
    ) -> candle_core::Result<(Option<Tensor>, Option<Tensor>)> {
        let (hidden_grad, bundle_grad) = self.gradients(hidden, gradient)?;
        Ok((Some(hidden_grad), Some(bundle_grad)))
    }
}

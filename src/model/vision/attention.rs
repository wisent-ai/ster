//! The tower's own attention: bidirectional over one image's patches, no
//! mask and no rotary, as Transformers' `SiglipAttention`
//! (`models/siglip/modeling_siglip.py`) computes it. Scores and the softmax
//! are F32 whatever the weights are, for the reason the decoder's are
//! (`src/model/mod.rs`): the softmax sums over every key. Also the one
//! projection every tower and projector linear is: the stored weight and
//! bias, plus the LoRA adapter `--train-vision` placed on it.

use candle_core::{DType, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, ops::softmax_last_dim};

use crate::lora::{Adapter, Adapters};

/// A stored linear with its adapter, when one sits on its module. The
/// adapter applies when a pass is `adapted`; a frozen reference (DPO's)
/// reads the stored weights alone, as the decoder's `Route::Base` does.
#[derive(Debug, Clone)]
pub(super) struct Adapted {
    base: Linear,
    adapter: Option<Adapter>,
}

impl Adapted {
    /// The `[outputs, inputs]` weight and bias below `builder`, and the
    /// adapter `adapters` holds for that module.
    pub fn load(inputs: usize, outputs: usize, builder: VarBuilder<'_>, adapters: &Adapters) -> Result<Self> {
        let adapter = adapters.vision(&builder.prefix()).cloned();
        Ok(Self {
            base: linear(inputs, outputs, builder)?,
            adapter,
        })
    }

    /// `xs` is `[images, patches, inputs]`.
    pub fn forward(&self, xs: &Tensor, adapted: bool) -> Result<Tensor> {
        let stored = self.base.forward(xs)?;
        match (&self.adapter, adapted) {
            (Some(adapter), true) => adapter.apply(&self.base, stored, xs),
            _ => Ok(stored),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct Attention {
    query: Adapted,
    key: Adapted,
    value: Adapted,
    out: Adapted,
    heads: usize,
    head_dim: usize,
}

impl Attention {
    /// `q_proj`, `k_proj`, `v_proj` and `out_proj` below `builder`, each
    /// `[hidden, hidden]` with a bias.
    pub fn load(hidden: usize, heads: usize, builder: VarBuilder<'_>, adapters: &Adapters) -> Result<Self> {
        let projection = |name: &str| Adapted::load(hidden, hidden, builder.pp(name), adapters);
        Ok(Self {
            query: projection("q_proj")?,
            key: projection("k_proj")?,
            value: projection("v_proj")?,
            out: projection("out_proj")?,
            heads,
            head_dim: hidden / heads,
        })
    }

    /// `[images, patches, hidden]` in, the same shape out.
    pub fn forward(&self, states: &Tensor, adapted: bool) -> Result<Tensor> {
        let (images, patches, hidden) = states.dims3()?;
        let split = |projection: &Adapted| -> Result<Tensor> {
            projection
                .forward(states, adapted)?
                .reshape((images, patches, self.heads, self.head_dim))?
                .transpose(1, 2)?
                .to_dtype(DType::F32)?
                .contiguous()
        };
        let (query, key, value) = (split(&self.query)?, split(&self.key)?, split(&self.value)?);
        let scale = (self.head_dim as f64).sqrt().recip();
        let scores = (query.matmul(&key.t()?.contiguous()?)? * scale)?;
        let mixed = softmax_last_dim(&scores)?
            .matmul(&value)?
            .to_dtype(states.dtype())?
            .transpose(1, 2)?
            .reshape((images, patches, hidden))?;
        self.out.forward(&mixed, adapted)
    }
}

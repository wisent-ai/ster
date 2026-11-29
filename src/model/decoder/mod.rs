//! The whole decoder: embeddings, the stack of blocks, the final norm and
//! the head — plus the one entry every caller runs a forward pass through.

mod batch;
mod decode;
mod embeddings;
mod load;
mod stack;

use wisent_errors::Fallible as Result;
use candle_core::Tensor;
use candle_nn::{Embedding, Linear};
use candle_transformers::models::llama::Config;

use crate::failures::lifted;
use crate::lora::Adapters;

use super::{
    Architecture, Cache, ClampSession, ForwardOutput, Memory, Mode, Readout, SteeringPlan,
    attention::attend::{packed_causal_mask, padded_causal_mask},
    deepseek4::HyperHead,
    depth::DepthMix,
    layer::{DecoderLayer, altup::StreamProjections, norm::Norm},
};
use embeddings::{NgramEmbeddings, PerLayerEmbeddings};

#[derive(Debug, Clone)]
pub struct SteeringLlama {
    embeddings: Embedding,
    /// The learned position table and how many rows it keeps before
    /// position zero (GPT-2, OPT, GPT-BigCode).
    positions: Option<(Embedding, usize)>,
    /// BLOOM's norm straight after the embedding.
    embedding_norm: Option<Norm>,
    layers: Vec<DecoderLayer>,
    /// Gemma 4's per-layer input tables.
    per_layer: Option<PerLayerEmbeddings>,
    /// LongCat-Flash-Lite's n-gram tables.
    ngram: Option<NgramEmbeddings>,
    /// Gemma 3n's projections into and out of its AltUp streams.
    streams: Option<StreamProjections>,
    /// HRM-Text's starting low state (`model.z_L_init`).
    low_start: Option<Tensor>,
    /// Kimi-K3's attention-residual mix before the final norm.
    depth_output: Option<DepthMix>,
    /// DeepSeek-V4's collapse of its residual streams before the final norm.
    hyper_head: Option<HyperHead>,
    final_norm: Norm,
    lm_head: Linear,
    config: Config,
    architecture: Architecture,
    adapters: Adapters,
    /// What each pass keeps for its backward pass and how it attends.
    memory: Memory,
}

impl SteeringLlama {
    pub fn adapters(&self) -> &crate::lora::Adapters {
        &self.adapters
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn architecture(&self) -> &Architecture {
        &self.architecture
    }

    /// Sets what every later pass keeps for its backward pass and how it
    /// attends, refused when it cannot ([`Memory::admitted`]).
    pub fn set_memory(&mut self, memory: Memory, model: &str) -> Result<()> {
        let carried = [
            self.streams.as_ref().map(|_| "Gemma 3n's AltUp streams"),
            (self.architecture.hyper_connections.as_ref()).map(|_| "hyper-connection streams"),
            self.depth_output.as_ref().map(|_| "attention residuals"),
        ];
        let architecture = &self.architecture;
        let whole = [
            (architecture.inkling.as_ref()).map(|_| "Inkling's relative-distance attention"),
            (architecture.compressed.as_ref()).map(|_| "DeepSeek-V4's compressed attention"),
            (architecture.sparse_index.as_ref()).map(|_| "DeepSeek Sparse Attention's indexer"),
            (architecture.block_index.as_ref()).map(|_| "MiniMax Sparse Attention's indexer"),
        ];
        let streams = carried.into_iter().flatten().next();
        memory.admitted(model, streams, whole.into_iter().flatten().next())?;
        self.memory = memory;
        Ok(())
    }

    pub fn forward(
        &self,
        tokens: &Tensor,
        index_pos: usize,
        cache: &mut Cache,
        steering: Option<&SteeringPlan>,
        capture_layers: &[usize],
    ) -> Result<ForwardOutput> {
        self.forward_pass(
            tokens,
            index_pos,
            cache,
            steering,
            capture_layers,
            Mode::DECODE,
        )
    }

    /// [`SteeringLlama::forward`] with `clamp`, when given, holding every
    /// concept it bounds to its threshold on the state its layer writes, at
    /// every position of this pass (the whole prompt on a generation's first
    /// pass, the one sampled token on each pass after it), after any
    /// steering vector there is added. `None` is `forward` exactly.
    pub fn forward_clamped(
        &self,
        tokens: &Tensor,
        index_pos: usize,
        cache: &mut Cache,
        steering: Option<&SteeringPlan>,
        clamp: Option<&mut ClampSession>,
    ) -> Result<ForwardOutput> {
        self.decode(
            tokens,
            index_pos,
            cache,
            steering,
            clamp,
            &[],
            None,
            Mode::DECODE,
        )
        .map_err(lifted)
    }

    /// `mode` picks the kernels, the adapter route and the readout; every
    /// other argument is unchanged. A refusal a layer declared comes out as
    /// that refusal.
    pub fn forward_pass(
        &self,
        tokens: &Tensor,
        index_pos: usize,
        cache: &mut Cache,
        steering: Option<&SteeringPlan>,
        capture_layers: &[usize],
        mode: Mode,
    ) -> Result<ForwardOutput> {
        self.decode(
            tokens,
            index_pos,
            cache,
            steering,
            None,
            capture_layers,
            None,
            mode,
        )
        .map_err(lifted)
    }
}

impl SteeringLlama {
    /// Cohere multiplies its final logits by `logit_scale`, Granite divides
    /// them by `logits_scaling` and Inkling by `logits_mup_width_multiplier`;
    /// Gemma 2 and 3 bound them to `(-cap, cap)` with a tanh; Inkling scores
    /// only the first `unpadded_vocab_size` tokens.
    fn soft_cap(&self, logits: Tensor) -> candle_core::Result<Tensor> {
        let logits = match self.architecture.logits_multiplier {
            Some(multiplier) => (logits * multiplier)?,
            None => logits,
        };
        let logits = match self.architecture.vocabulary_limit {
            Some(limit) if limit < logits.dim(candle_core::D::Minus1)? => logits
                .narrow(candle_core::D::Minus1, 0, limit)?
                .contiguous()?,
            _ => logits,
        };
        match self.architecture.final_softcap {
            Some(cap) => (logits / cap)?.tanh()? * cap,
            None => Ok(logits),
        }
    }
}

/// The padded causal masks one batch needs: full attention, and the sliding
/// window when the model has local layers.
pub(super) struct BatchMasks {
    full: Tensor,
    windowed: Option<Tensor>,
}

impl BatchMasks {
    fn for_window(&self, window: Option<usize>) -> &Tensor {
        match (window, &self.windowed) {
            (Some(_), Some(windowed)) => windowed,
            _ => &self.full,
        }
    }
}

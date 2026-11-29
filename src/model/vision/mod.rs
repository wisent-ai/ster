//! Image input for Wisent's own vision-language models: a SigLIP-layout
//! vision tower, a LLaVA-layout projector, and the projected features
//! spliced into the Llama decoder at its image tokens. The exact config
//! keys, tensor names, preprocessing and token layout are the contract on
//! docs/guide/models/vision.md, which Zrodlo's pretraining writes to.
//!
//! The tower and projector are base weights, mapped read-only like the
//! decoder's. `--train-vision` places LoRA adapters beside the projector's
//! linears, or beside every tower projection as well (`crate::lora::vision`).

mod attention;
mod config;
pub(crate) mod preprocess;
mod splice;
mod tower;

use std::path::Path;

use wisent_errors::Fallible as Result;
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;

pub(crate) use config::Spec;
pub use splice::Images;

use preprocess::Processor;
use tower::Tower;

/// A loaded tower with its projector and the preprocessing its checkpoint
/// states.
#[derive(Debug, Clone)]
pub(crate) struct Vision {
    spec: Spec,
    processor: Processor,
    tower: Tower,
}

impl Vision {
    /// The tower and projector `spec` sizes, below the checkpoint root
    /// `root`, preprocessing as `processor` states, with every vision
    /// adapter `adapters` holds.
    pub fn load(
        spec: Spec,
        processor: Processor,
        root: &VarBuilder<'_>,
        adapters: &crate::lora::Adapters,
    ) -> candle_core::Result<Self> {
        let tower = Tower::load(&spec, root, adapters)?;
        Ok(Self {
            spec,
            processor,
            tower,
        })
    }

    /// The token each image's features replace.
    pub fn image_token(&self) -> u32 {
        self.spec.image_token
    }

    /// Image tokens per image.
    pub fn tokens_per_image(&self) -> usize {
        self.spec.tokens()
    }

    /// The image at `path`, preprocessed: `[channels, size, size]` F32.
    pub fn pixels(&self, path: &Path, device: &Device) -> Result<Tensor> {
        self.processor.pixels(path, device)
    }

    /// The features of `pixels`, one preprocessed image each, in order;
    /// `adapted` adds every vision adapter, and a frozen reference leaves
    /// them out.
    pub fn encode(&self, pixels: &[&Tensor], adapted: bool) -> Result<Images> {
        let stacked = Tensor::stack(pixels, 0)?;
        Ok(Images::new(self.spec.image_token, self.tower.forward(&stacked, adapted)?))
    }
}

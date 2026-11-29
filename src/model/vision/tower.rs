//! The vision tower and the projector: SigLIP's vision transformer
//! (`SiglipVisionEmbeddings`, `SiglipEncoderLayer`, `SiglipVisionTransformer`
//! in Transformers' `models/siglip/modeling_siglip.py`) under
//! `vision_tower.vision_model.`, and LLaVA's two-layer projector
//! (`LlavaMultiModalProjector`, `models/llava/modeling_llava.py`) under
//! `multi_modal_projector.`. The features are the post-norm output of every
//! patch, as PaliGemma's `get_image_features` takes them.

use candle_core::{Result, Tensor};
use candle_nn::{Activation, LayerNorm, Linear, Module, VarBuilder, layer_norm};

use crate::lora::Adapters;

use super::attention::{Adapted, Attention};
use super::config::{PROJECTOR_ROOT, Spec, TOWER_ROOT};

/// One pre-norm encoder layer.
#[derive(Debug, Clone)]
struct Layer {
    norm1: LayerNorm,
    attention: Attention,
    norm2: LayerNorm,
    fc1: Adapted,
    fc2: Adapted,
    act: Activation,
}

impl Layer {
    fn load(spec: &Spec, builder: VarBuilder<'_>, adapters: &Adapters) -> Result<Self> {
        Ok(Self {
            norm1: layer_norm(spec.hidden, spec.eps, builder.pp("layer_norm1"))?,
            attention: Attention::load(spec.hidden, spec.heads, builder.pp("self_attn"), adapters)?,
            norm2: layer_norm(spec.hidden, spec.eps, builder.pp("layer_norm2"))?,
            fc1: Adapted::load(spec.hidden, spec.intermediate, builder.pp("mlp.fc1"), adapters)?,
            fc2: Adapted::load(spec.intermediate, spec.hidden, builder.pp("mlp.fc2"), adapters)?,
            act: spec.act,
        })
    }

    fn forward(&self, states: &Tensor, adapted: bool) -> Result<Tensor> {
        let attended = self.attention.forward(&self.norm1.forward(states)?, adapted)?;
        let states = (states + attended)?;
        let inner = self.fc1.forward(&self.norm2.forward(&states)?, adapted)?;
        let mlp = self.fc2.forward(&self.act.forward(&inner)?, adapted)?;
        states + mlp
    }
}

#[derive(Debug, Clone)]
pub(super) struct Tower {
    /// The patch convolution as a matrix `[hidden, channels · patch²]`: a
    /// convolution whose stride is its kernel is one product per patch.
    patch: Linear,
    /// `[patches, hidden]`, row `n` added to patch `n`.
    positions: Tensor,
    layers: Vec<Layer>,
    post: LayerNorm,
    project_in: Adapted,
    project_act: Activation,
    project_out: Adapted,
    channels: usize,
    side: usize,
    grid: usize,
}

impl Tower {
    /// The tower and the projector `spec` sizes, below the checkpoint's root,
    /// with every adapter `adapters` holds for their projections.
    pub fn load(spec: &Spec, root: &VarBuilder<'_>, adapters: &Adapters) -> Result<Self> {
        let model = root.pp(TOWER_ROOT);
        let embeddings = model.pp("embeddings.patch_embedding");
        let flat = spec.channels * spec.patch * spec.patch;
        let weight = embeddings
            .get((spec.hidden, spec.channels, spec.patch, spec.patch), "weight")?
            .reshape((spec.hidden, flat))?;
        let bias = embeddings.get(spec.hidden, "bias")?;
        let layers = (0..spec.layers)
            .map(|index| Layer::load(spec, model.pp(format!("encoder.layers.{index}")), adapters))
            .collect::<Result<Vec<_>>>()?;
        let projector = root.pp(PROJECTOR_ROOT);
        let text = spec.text_hidden;
        Ok(Self {
            patch: Linear::new(weight, Some(bias)),
            positions: model
                .pp("embeddings.position_embedding")
                .get((spec.tokens(), spec.hidden), "weight")?,
            layers,
            post: layer_norm(spec.hidden, spec.eps, model.pp("post_layernorm"))?,
            project_in: Adapted::load(spec.hidden, text, projector.pp("linear_1"), adapters)?,
            project_act: spec.projector_act,
            project_out: Adapted::load(text, text, projector.pp("linear_2"), adapters)?,
            channels: spec.channels,
            side: spec.patch,
            grid: spec.grid(),
        })
    }

    /// `[images, channels, size, size]` cut into `[images, patches,
    /// channels · patch²]`: patches row-major, each flattened channel, then
    /// row in the patch, then column, the order the convolution's weight is.
    pub fn patches(&self, pixels: &Tensor) -> Result<Tensor> {
        let images = pixels.dim(0)?;
        let (grid, side) = (self.grid, self.side);
        pixels
            .reshape((images, self.channels, grid, side, grid, side))?
            .permute((0, 2, 4, 1, 3, 5))?
            .reshape((images, grid * grid, self.channels * side * side))
    }

    /// The patch embeddings with positions, `[images, patches, hidden]`.
    pub fn embed(&self, pixels: &Tensor) -> Result<Tensor> {
        let pixels = pixels.to_dtype(self.positions.dtype())?;
        self.patch
            .forward(&self.patches(&pixels)?)?
            .broadcast_add(&self.positions)
    }

    /// Projected features `[images · patches, text hidden]`, image by image
    /// and each image's patches row-major: the rows that replace the image
    /// tokens in order. `adapted` adds every adapter the tower holds; a
    /// frozen reference pass reads the stored weights alone.
    pub fn forward(&self, pixels: &Tensor, adapted: bool) -> Result<Tensor> {
        let mut states = self.embed(pixels)?;
        for layer in &self.layers {
            states = layer.forward(&states, adapted)?;
        }
        let projected = self.project_in.forward(&self.post.forward(&states)?, adapted)?;
        let features = self
            .project_out
            .forward(&self.project_act.forward(&projected)?, adapted)?;
        let (images, patches, width) = features.dims3()?;
        features.reshape((images * patches, width))
    }
}

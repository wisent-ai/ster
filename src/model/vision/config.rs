//! The vision settings a Wisent vision-language `config.json` states: the
//! Llama decoder's config with `image_token_id`, `projector_hidden_act` and
//! a SigLIP-layout `vision_config` beside its own keys
//! (docs/guide/models/vision.md). Every key is required; none has a default.

use std::path::Path;

use wisent_errors::Fallible as Result;
use neurony::Activation;
use dane::Value;

use crate::failures::model::{Stated, Unrunnable, settings, stated as shown};
use crate::lora::{VisionSite, VisionTraining};
use crate::model::keys::{number, text, whole};

/// The decoder family whose config carries the vision keys.
const DECODER: &str = "llama";
/// The layout `vision_config.model_type` must name: Transformers' SigLIP
/// vision tower (`models/siglip/configuration_siglip.py`).
const TOWER: &str = "siglip_vision_model";
/// The two activations a tower MLP or the projector may name, as
/// Transformers' `ACT2FN` spells them (`models/../activations.py`).
const GELU_TANH: &str = "gelu_pytorch_tanh";
const GELU_ERF: &str = "gelu";
/// Where the tower and the projector sit below the checkpoint's root.
pub(super) const TOWER_ROOT: &str = "vision_tower.vision_model";
pub(super) const PROJECTOR_ROOT: &str = "multi_modal_projector";

/// Everything the tower, the projector and the splice are sized by.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Spec {
    pub image_token: u32,
    pub projector_act: Activation,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub channels: usize,
    pub image_size: usize,
    pub patch: usize,
    pub eps: f64,
    pub act: Activation,
    /// The decoder's `hidden_size`, the projector's output width.
    pub text_hidden: usize,
}

impl Spec {
    /// Patches along one side of the square image.
    pub fn grid(&self) -> usize {
        self.image_size / self.patch
    }

    /// Patches per image, which is also image tokens per image.
    pub fn tokens(&self) -> usize {
        self.grid() * self.grid()
    }

    /// The projections `training` adapts, in the order their adapters are
    /// drawn: the projector's two, then, for the tower, each layer's
    /// attention and MLP projections.
    pub fn sites(&self, training: VisionTraining) -> Vec<VisionSite> {
        let site = |module: String, outputs: usize, inputs: usize| VisionSite {
            module,
            outputs,
            inputs,
        };
        let (hidden, text) = (self.hidden, self.text_hidden);
        let mut sites = vec![
            site(format!("{PROJECTOR_ROOT}.linear_1"), text, hidden),
            site(format!("{PROJECTOR_ROOT}.linear_2"), text, text),
        ];
        if training == VisionTraining::Tower {
            for layer in 0..self.layers {
                let at = format!("{TOWER_ROOT}.encoder.layers.{layer}");
                for projection in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    sites.push(site(format!("{at}.self_attn.{projection}"), hidden, hidden));
                }
                sites.push(site(format!("{at}.mlp.fc1"), self.intermediate, hidden));
                sites.push(site(format!("{at}.mlp.fc2"), hidden, self.intermediate));
            }
        }
        sites
    }

    /// The vision settings of `raw`, the decoder config read from `path`
    /// whose vocabulary is `vocab` ids wide and residual `text_hidden`;
    /// `None` when it is not a Llama config stating `vision_config`.
    pub fn read(raw: &Value, path: &Path, vocab: usize, text_hidden: usize) -> Result<Option<Self>> {
        if text(raw, "model_type", path)? != Some(DECODER) || raw.get("vision_config").is_none() {
            return Ok(None);
        }
        let at = path.display();
        let required = |key: &str| -> Result<usize> {
            whole(raw, key, path)?
                .filter(|value| *value > 0)
                .or_refuse(raw, &[key], || {
                    format!("{at} states vision_config, and its {key} is absent or zero; a vision-language checkpoint states it as a positive whole number (docs/guide/models/vision.md)")
                })
        };
        let tower = text(raw, "vision_config.model_type", path)?;
        if tower != Some(TOWER) {
            return Err(settings(
                Unrunnable::Unimplemented,
                format!("{at}: vision_config.model_type names {tower:?}; Ster runs the {TOWER} tower layout only (docs/guide/models/vision.md)"),
                shown(raw, &["vision_config.model_type"]),
            ));
        }
        let spec = Self {
            image_token: whole(raw, "image_token_id", path)?
                .or_refuse(raw, &["image_token_id"], || {
                    format!("{at} states vision_config and no image_token_id; a vision-language checkpoint names the token its image features replace")
                })?
                .try_into()
                // discarded: a list of the wrong length is none
                .ok()
                .filter(|id: &u32| *id > 0 && (*id as usize) < vocab)
                .ok_or_else(|| {
                    settings(
                        Unrunnable::OutOfRange,
                        format!("{at}: image_token_id is 0, the id training rows are padded with, or outside the vocabulary of {vocab} ids; reserve an id from 1 to {vocab} exclusive"),
                        shown(raw, &["image_token_id", "vocab_size"]),
                    )
                })?,
            projector_act: activation(raw, "projector_hidden_act", path)?,
            hidden: required("vision_config.hidden_size")?,
            intermediate: required("vision_config.intermediate_size")?,
            layers: required("vision_config.num_hidden_layers")?,
            heads: required("vision_config.num_attention_heads")?,
            channels: required("vision_config.num_channels")?,
            image_size: required("vision_config.image_size")?,
            patch: required("vision_config.patch_size")?,
            eps: number(raw, "vision_config.layer_norm_eps", path)?
                .filter(|eps| eps.is_finite() && *eps > 0.0)
                .or_refuse(raw, &["vision_config.layer_norm_eps"], || {
                    format!("{at}: vision_config.layer_norm_eps is absent or not a positive finite number")
                })?,
            act: activation(raw, "vision_config.hidden_act", path)?,
            text_hidden,
        };
        spec.consistent(raw, path)?;
        Ok(Some(spec))
    }

    /// Refuses sizes that disagree with each other or with RGB input.
    fn consistent(&self, raw: &Value, path: &Path) -> Result<()> {
        let at = path.display();
        let rgb = super::preprocess::RGB;
        let contradiction: Option<(String, &[&str])> = if self.channels != rgb {
            Some((
                format!("{at}: vision_config.num_channels is {}, and Ster decodes every image to {rgb} RGB channels", self.channels),
                &["vision_config.num_channels"],
            ))
        } else if self.image_size % self.patch != 0 {
            Some((
                format!("{at}: vision_config.image_size {} is not a multiple of patch_size {}, so the patches do not tile the image", self.image_size, self.patch),
                &["vision_config.image_size", "vision_config.patch_size"],
            ))
        } else if self.hidden % self.heads != 0 {
            Some((
                format!("{at}: vision_config.hidden_size {} is not a multiple of num_attention_heads {}", self.hidden, self.heads),
                &["vision_config.hidden_size", "vision_config.num_attention_heads"],
            ))
        } else {
            None
        };
        match contradiction {
            Some((detail, keys)) => Err(settings(
                Unrunnable::Contradictory,
                detail,
                shown(raw, keys),
            )),
            None => Ok(()),
        }
    }
}

/// The activation `key` names: `gelu_pytorch_tanh` or `gelu`.
fn activation(raw: &Value, key: &str, path: &Path) -> Result<Activation> {
    match text(raw, key, path)? {
        Some(GELU_TANH) => Ok(Activation::GeluPytorchTanh),
        Some(GELU_ERF) => Ok(Activation::Gelu),
        named => Err(settings(
            Unrunnable::Unimplemented,
            format!(
                "{}: {key} names {named:?}; Ster runs {GELU_TANH:?} and {GELU_ERF:?}",
                path.display()
            ),
            shown(raw, &[key]),
        )),
    }
}

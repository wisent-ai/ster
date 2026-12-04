//! LoRA on a vision-language model's image path: the projector alone, or the
//! projector and every tower layer's attention and MLP projections, with the
//! decoder's adapter mechanics (the same [`Adapter`](super::Adapter), the
//! same seeded draw, the same `alpha / rank` scale). A pair is named after
//! the base module it adapts, `{module}.a` and `{module}.b`, where
//! `{module}` is the checkpoint's own path (`multi_modal_projector.linear_1`,
//! `vision_tower.vision_model.encoder.layers.3.self_attn.q_proj`), so a merge
//! folds it into `{module}.weight` (docs/guide/models/vision.md).

use wisent_errors::Fallible as Result;
use dane::{FromData, ToData};

use super::Artifact;
use crate::failures::{model::vision as causes, refuse};
use crate::model::vision::Spec;

/// Which part of the image path `--train-vision` adapts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ToData, FromData, argumenty::Choice)]
#[data(rename_all = "snake_case")]
pub enum VisionTraining {
    /// `multi_modal_projector.linear_1` and `linear_2`.
    Projector,
    /// The projector, and in every tower layer `self_attn.q_proj`, `k_proj`,
    /// `v_proj`, `out_proj`, `mlp.fc1` and `mlp.fc2`.
    Tower,
}

impl VisionTraining {
    pub fn name(self) -> &'static str {
        match self {
            Self::Projector => "projector",
            Self::Tower => "tower",
        }
    }
}

/// One vision projection an adapter sits beside: the module path its weight
/// is stored under, without `.weight`, and that weight's `[outputs, inputs]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionSite {
    pub module: String,
    pub outputs: usize,
    pub inputs: usize,
}

impl VisionSite {
    /// The on-disk names of the two factors of the adapter on `module`.
    pub fn tensor_names(module: &str) -> (String, String) {
        (format!("{module}.a"), format!("{module}.b"))
    }

    /// The on-disk name of the DoRA magnitude vector on `module`.
    pub fn magnitude_name(module: &str) -> String {
        format!("{module}.magnitude")
    }
}

/// The sites `training` adapts on `model`, whose tower `vision` sizes; none
/// when nothing of the image path is trained, and the refusal of training
/// it on a model without one.
pub(crate) fn sites(
    training: Option<VisionTraining>,
    vision: Option<&Spec>,
    model: &str,
) -> Result<Vec<VisionSite>> {
    match (training, vision) {
        (None, _) => Ok(Vec::new()),
        (Some(training), Some(vision)) => Ok(vision.sites(training)),
        (Some(training), None) => Err(refuse(
            &causes::UNTRAINABLE,
            &[("model", model), ("part", training.name()), ("step", "training")],
        )),
    }
}

/// Refuses `--train-vision` on a full-parameter run of `subject`, which
/// trains the decoder's own weights and creates no adapter to place.
pub fn refuse_full(full: bool, training: Option<VisionTraining>, subject: &str) -> Result<()> {
    match (full, training) {
        (true, Some(training)) => Err(refuse(
            &causes::FULL_UNADAPTED,
            &[("subject", subject), ("part", training.name())],
        )),
        _ => Ok(()),
    }
}

impl Artifact {
    /// Refuses vision adapters that do not fit `model`, whose tower
    /// `vision` sizes: a model without a tower, a module the tower does not
    /// have, or factors of another width.
    pub(crate) fn vision_fit(&self, vision: Option<&Spec>, model: &str) -> Result<()> {
        if self.vision_modules.is_empty() {
            return Ok(());
        }
        let Some(vision) = vision else {
            // fallback: no vision training named is refused naming the part as vision.
            let part = self.vision.map_or("vision", VisionTraining::name);
            return Err(refuse(
                &causes::UNTRAINABLE,
                &[("model", model), ("part", part), ("step", "attaching")],
            ));
        };
        self.validate_vision_widths(&vision.sites(VisionTraining::Tower), model)
    }

    /// Refuses carrying vision adapters into `step`, a format with no place
    /// for them.
    pub fn text_only(&self, step: &str) -> Result<()> {
        match self.vision_modules.first() {
            Some(module) => Err(refuse(
                &causes::UNEXPORTABLE,
                &[
                    ("step", step),
                    ("module", module),
                    ("count", &self.vision_modules.len().to_string()),
                ],
            )),
            None => Ok(()),
        }
    }
}

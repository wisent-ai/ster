//! The document a representation edit travels in (`ster tune reft`): the
//! model it was learned on, its layer and rank, and its three tensors as
//! rows of numbers — `down` and `up` `[rank, hidden]`, `bias` `[rank]` —
//! which [`crate::model::Edit`] applies as `h + upᵀ (down · h + bias)`.

use std::{collections::BTreeMap, fs, path::Path};

use candle_core::{DType, Device, Tensor};
use dane::{FromData, ToData};
use wisent_errors::Fallible as Result;

use crate::failures::{
    file, refuse,
    tune::reft::{INTERVENTION_FOREIGN, INTERVENTION_MALFORMED},
};
use crate::model::Edit;

use super::ARTIFACT_SCHEMA_VERSION;

/// What an intervention is called in a refusal of its file.
const ROLE: &str = "the intervention";
/// What an intervention file holds, as a refusal of its JSON names it.
const FORM: &str = "an intervention written by ster tune reft";

/// A learned representation edit and where it was learned.
#[derive(Debug, Clone, ToData, FromData)]
pub struct Intervention {
    pub schema_version: u32,
    pub product: String,
    pub model: String,
    /// The edit's form: `direft`, the only one written.
    pub method: String,
    pub layer: usize,
    pub rank: usize,
    pub hidden_size: usize,
    pub down: Vec<Vec<f32>>,
    pub up: Vec<Vec<f32>>,
    pub bias: Vec<f32>,
    #[data(default)]
    pub metadata: BTreeMap<String, String>,
}

impl Intervention {
    /// The intervention at `path`, refused when it is not one.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|error| file::read::refusal(ROLE, path, &error))?;
        let value: Self = dane::from_slice(&bytes).map_err(|error| file::json::refusal(ROLE, FORM, path, &error))?;
        value.validate(path)?;
        Ok(value)
    }

    /// Writes the intervention to `path`.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate(path)?;
        let left = "no intervention was written there";
        if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            // lifetime: the directory of the intervention the caller names, kept as the caller's.
            fs::create_dir_all(parent).map_err(|error| file::write::refusal("creating the directory of", ROLE, path, left, &error))?;
        }
        // lifetime: the intervention file the caller names, kept until the caller removes it.
        fs::write(path, crate::json::compact(self).into_bytes()).map_err(|error| file::write::refusal("writing", ROLE, path, left, &error))
    }

    /// Refuses an intervention whose tensors are not the shapes its rank
    /// and width say, hold a value that is not finite, or that no Ster
    /// trainer writes.
    fn validate(&self, path: &Path) -> Result<()> {
        let refused = |what: &str| {
            refuse(
                &INTERVENTION_MALFORMED,
                &[
                    ("path", &path.display().to_string()),
                    ("what", what),
                    ("rank", &self.rank.to_string()),
                    ("hidden", &self.hidden_size.to_string()),
                ],
            )
        };
        if self.schema_version != ARTIFACT_SCHEMA_VERSION || self.product != "ster" || self.method != "direft" {
            return Err(refused(&format!(
                "it states schema {}, product {:?} and method {:?}, and an intervention is schema {ARTIFACT_SCHEMA_VERSION}, product \"ster\", method \"direft\"",
                self.schema_version, self.product, self.method
            )));
        }
        if self.rank == 0 || self.hidden_size == 0 {
            return Err(refused("its rank and hidden size must both be above zero"));
        }
        let rows_fit = |rows: &[Vec<f32>]| rows.len() == self.rank && rows.iter().all(|row| row.len() == self.hidden_size);
        if !rows_fit(&self.down) || !rows_fit(&self.up) || self.bias.len() != self.rank {
            return Err(refused("its down and up are not rank rows of hidden size values, or its bias not rank values"));
        }
        let finite = self.down.iter().chain(&self.up).flatten().chain(&self.bias).all(|value| value.is_finite());
        if !finite {
            return Err(refused("it holds a value that is not finite"));
        }
        Ok(())
    }

    /// Refuses applying the intervention to a model other than the one it
    /// was learned on: `model` of `width` and `layers` layers.
    pub fn check_fits(&self, path: &Path, model: &str, width: usize, layers: usize) -> Result<()> {
        if self.model == model && self.hidden_size == width && self.layer < layers {
            return Ok(());
        }
        Err(refuse(
            &INTERVENTION_FOREIGN,
            &[
                ("path", &path.display().to_string()),
                ("model", model),
                ("trained", &self.model),
                ("hidden", &self.hidden_size.to_string()),
                ("layer", &self.layer.to_string()),
                ("width", &width.to_string()),
                ("layers", &layers.to_string()),
            ],
        ))
    }

    /// The edit, its tensors on `device`.
    pub fn edit(&self, device: &Device) -> Result<Edit> {
        let matrix = |rows: &[Vec<f32>]| -> Result<Tensor> {
            let flat: Vec<f32> = rows.iter().flatten().copied().collect();
            Ok(Tensor::from_vec(flat, (self.rank, self.hidden_size), device)?)
        };
        Ok(Edit {
            down: matrix(&self.down)?,
            up: matrix(&self.up)?,
            bias: Tensor::from_vec(self.bias.clone(), self.rank, device)?,
        })
    }

    /// The intervention `edit` learned at `layer` on `model`, its tensors
    /// read back to the host.
    pub fn of(model: &str, layer: usize, edit: &Edit, metadata: BTreeMap<String, String>) -> Result<Self> {
        let rows = |tensor: &Tensor| -> Result<Vec<Vec<f32>>> { Ok(tensor.to_dtype(DType::F32)?.to_vec2::<f32>()?) };
        let (rank, hidden_size) = edit.down.dims2()?;
        Ok(Self {
            schema_version: ARTIFACT_SCHEMA_VERSION,
            product: "ster".to_owned(),
            model: model.to_owned(),
            method: "direft".to_owned(),
            layer,
            rank,
            hidden_size,
            down: rows(&edit.down)?,
            up: rows(&edit.up)?,
            bias: edit.bias.to_dtype(DType::F32)?.to_vec1::<f32>()?,
            metadata,
        })
    }
}

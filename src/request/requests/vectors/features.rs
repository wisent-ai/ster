//! `ster request vector/iti`, `vector/sae-feature` and `vector/sae-rank`:
//! the requests of `ster vector iti`, `sae feature` and `sae rank`, every
//! flag a camelCase field.

use wisent_errors::Fallible as Result;
use dane::FromData;

use super::super::{ModelRequest, Validate, defaults::*, require};
use super::{ARTIFACT_OUT, PAIRS};
use ster::{ChatChoice, Precision};

/// What the autoencoder field is called in a refusal of it.
const SAE: &str = "a directory or Hugging Face repository holding a sparse autoencoder";

#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct ItiRequest {
    #[data(flatten)]
    pub(in crate::request) model: ModelRequest,
    #[data(default)]
    pub(in crate::request) pairs: String,
    #[data(default)]
    pub(in crate::request) output: String,
    #[data(default = "default_layers")]
    pub(in crate::request) layers: String,
    /// How many heads the intervention moves; required.
    pub(in crate::request) heads: usize,
    /// Fraction of the pairs held out to rank the heads on; required.
    pub(in crate::request) holdout: f64,
    #[data(default = "default_chat_template")]
    pub(in crate::request) chat_template: ChatChoice,
    #[data(default = "default_precision")]
    pub(in crate::request) precision: Precision,
}

impl Validate for ItiRequest {
    fn validate(&self) -> Result<()> {
        self.model.check("vector/iti")?;
        require(&self.pairs, "vector/iti", "pairs", PAIRS, "--pairs")?;
        require(&self.output, "vector/iti", "output", ARTIFACT_OUT, "--output")
    }
}

/// Where the autoencoder is read from, as both SAE requests name it.
#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct SaePart {
    #[data(default)]
    pub(in crate::request) sae: String,
    #[data(default)]
    pub(in crate::request) sae_path: Option<String>,
    #[data(default)]
    pub(in crate::request) sae_revision: Option<String>,
}

#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct SaeFeatureRequest {
    #[data(flatten)]
    pub(in crate::request) model: ModelRequest,
    #[data(flatten)]
    pub(in crate::request) sae: SaePart,
    /// The layer the autoencoder reads; required.
    pub(in crate::request) layer: usize,
    /// The feature written; required.
    pub(in crate::request) feature: usize,
    #[data(default)]
    pub(in crate::request) output: String,
    #[data(default = "default_precision")]
    pub(in crate::request) precision: Precision,
}

impl Validate for SaeFeatureRequest {
    fn validate(&self) -> Result<()> {
        self.model.check("vector/sae-feature")?;
        require(&self.sae.sae, "vector/sae-feature", "sae", SAE, "--sae")?;
        require(&self.output, "vector/sae-feature", "output", ARTIFACT_OUT, "--output")
    }
}

#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct SaeRankRequest {
    #[data(flatten)]
    pub(in crate::request) model: ModelRequest,
    #[data(flatten)]
    pub(in crate::request) sae: SaePart,
    #[data(default)]
    pub(in crate::request) pairs: String,
    /// The layer the autoencoder reads; required.
    pub(in crate::request) layer: usize,
    /// How many features are listed; required.
    pub(in crate::request) top: usize,
    #[data(default = "default_chat_template")]
    pub(in crate::request) chat_template: ChatChoice,
    #[data(default = "default_precision")]
    pub(in crate::request) precision: Precision,
}

impl Validate for SaeRankRequest {
    fn validate(&self) -> Result<()> {
        self.model.check("vector/sae-rank")?;
        require(&self.sae.sae, "vector/sae-rank", "sae", SAE, "--sae")?;
        require(&self.pairs, "vector/sae-rank", "pairs", PAIRS, "--pairs")
    }
}

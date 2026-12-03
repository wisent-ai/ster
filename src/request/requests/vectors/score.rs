//! `ster request vector/score`: the request of `ster vector score`, every flag
//! a camelCase field.

use wisent_errors::Fallible as Result;
use dane::FromData;

use super::super::{ModelRequest, Validate, defaults::*, require};
use super::ARTIFACT;
use ster::{ChatChoice, Precision};

#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct ScoreRequest {
    #[data(flatten)]
    pub(in crate::request) model: ModelRequest,
    #[data(default)]
    pub(in crate::request) vector: String,
    /// The layer every token is read at; required.
    pub(in crate::request) layer: usize,
    /// The text to score.
    #[data(default)]
    pub(in crate::request) text: String,
    #[data(default = "default_chat_template")]
    pub(in crate::request) chat_template: ChatChoice,
    #[data(default = "default_precision")]
    pub(in crate::request) precision: Precision,
}

impl Validate for ScoreRequest {
    fn validate(&self) -> Result<()> {
        self.model.check("vector/score")?;
        require(&self.vector, "vector/score", "vector", ARTIFACT, "--vector")?;
        require(
            &self.text,
            "vector/score",
            "text",
            "the text to score",
            "--text",
        )
    }
}

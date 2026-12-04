//! A train request and an optimize request: a direction fitted from a pair
//! set, or chosen on the pairs held out.

use super::*;

#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct TrainRequest {
    #[data(flatten)]
    pub(in crate::request) model: ModelRequest,
    #[data(default)]
    pub(in crate::request) pairs: String,
    #[data(default)]
    pub(in crate::request) output: String,
    #[data(default = "default_layers")]
    pub(in crate::request) layers: String,
    #[data(default = "default_method")]
    pub(in crate::request) method: TrainingMethod,
    /// `auto` reads every pair through the model's own chat template when it
    /// publishes one, `off` reads it as raw text. A direction is fitted in
    /// whatever space the pairs were read in and added in whatever space
    /// generation runs in.
    #[data(default = "default_chat_template")]
    pub(in crate::request) chat_template: ChatChoice,
    /// The dtype the base weights are mapped at: `f32`, `f16`, or `bf16`. A
    /// direction is fitted in whatever space the prompts were read in, so two
    /// artifacts trained at different precisions are not interchangeable.
    #[data(default = "default_precision")]
    pub(in crate::request) precision: Precision,
    /// The positions each side's read keeps, as `--position` takes them;
    /// absent is `last`.
    #[data(default)]
    pub(in crate::request) position: Option<String>,
    #[data(flatten)]
    pub(in crate::request) estimator: EstimatorRequest,
}

impl Validate for TrainRequest {
    fn validate(&self) -> Result<()> {
        self.model.check("vector/train")?;
        require(&self.pairs, "vector/train", "pairs", PAIRS, "--pairs")?;
        require(&self.output, "vector/train", "output", ARTIFACT_OUT, "--output")
    }
}

#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct OptimizeRequest {
    #[data(flatten)]
    pub(in crate::request) model: ModelRequest,
    #[data(default)]
    pub(in crate::request) pairs: String,
    #[data(default)]
    pub(in crate::request) output: String,
    #[data(default = "default_chat_template")]
    pub(in crate::request) chat_template: ChatChoice,
    #[data(default = "default_precision")]
    pub(in crate::request) precision: Precision,
    #[data(default = "default_layers")]
    pub(in crate::request) layers: String,
    /// Fraction of the pairs held out to rank candidates on; required.
    pub(in crate::request) holdout: f64,
    /// The positions ranked, comma-separated, as `--positions` takes them;
    /// absent is `last`.
    #[data(default)]
    pub(in crate::request) positions: Option<String>,
    #[data(flatten)]
    pub(in crate::request) estimator: EstimatorRequest,
    /// Strengths the chosen artifact is measured at on the held-out pairs,
    /// as `--strengths` takes them; empty measures none.
    #[data(default)]
    pub(in crate::request) strengths: Vec<f64>,
    #[data(default)]
    pub(in crate::request) batch_size: Option<usize>,
    #[data(default)]
    pub(in crate::request) max_sequence: Option<usize>,
    #[data(default)]
    pub(in crate::request) neutral: Option<String>,
    #[data(default)]
    pub(in crate::request) neutral_tokens: Option<usize>,
}

impl Validate for OptimizeRequest {
    fn validate(&self) -> Result<()> {
        const OPERATION: &str = "vector/optimize";
        self.model.check(OPERATION)?;
        require(&self.pairs, OPERATION, "pairs", PAIRS, "--pairs")?;
        require(&self.output, OPERATION, "output", ARTIFACT_OUT, "--output")?;
        check_strengths(OPERATION, &self.strengths, self.batch_size, self.max_sequence)?;
        check_neutral(self.neutral.as_deref(), self.neutral_tokens)
    }
}

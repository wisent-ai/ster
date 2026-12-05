//! A train request and an optimize request: a direction fitted from a pair
//! set, or chosen on the pairs held out.

use super::*;

#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct TrainRequest {
    #[data(flatten)]
    pub(in crate::request) model: ModelRequest,
    pub(in crate::request) pairs: String,
    pub(in crate::request) output: String,
    /// The layers fitted, as `--layers` takes them; absent fits every layer.
    pub(in crate::request) layers: Option<String>,
    /// caa, pca, logistic or another method `--method` takes; required.
    pub(in crate::request) method: TrainingMethod,
    /// `auto` reads every pair through the model's own chat template when it
    /// publishes one, `off` reads it as raw text; absent is `auto`. A
    /// direction is fitted in whatever space the pairs were read in and
    /// added in whatever space generation runs in.
    pub(in crate::request) chat_template: Option<ChatChoice>,
    /// The dtype the base weights are mapped at: `f32`, `f16`, or `bf16`;
    /// required. A direction is fitted in whatever space the prompts were
    /// read in, so two artifacts trained at different precisions are not
    /// interchangeable.
    pub(in crate::request) precision: Precision,
    /// The positions each side's read keeps, as `--position` takes them;
    /// required.
    pub(in crate::request) position: String,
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
    pub(in crate::request) pairs: String,
    pub(in crate::request) output: String,
    /// Absent applies the model's own template when it publishes one.
    pub(in crate::request) chat_template: Option<ChatChoice>,
    pub(in crate::request) precision: Precision,
    /// The layers ranked, as `--layers` takes them; absent ranks every layer.
    pub(in crate::request) layers: Option<String>,
    /// Fraction of the pairs held out to rank candidates on; required.
    pub(in crate::request) holdout: f64,
    /// The positions ranked, comma-separated, as `--positions` takes them;
    /// required.
    pub(in crate::request) positions: String,
    #[data(flatten)]
    pub(in crate::request) estimator: EstimatorRequest,
    /// Strengths the chosen artifact is measured at on the held-out pairs,
    /// as `--strengths` takes them; empty measures none.
    #[data(default)]
    pub(in crate::request) strengths: Vec<f64>,
    pub(in crate::request) batch_size: Option<usize>,
    pub(in crate::request) max_sequence: Option<usize>,
    pub(in crate::request) neutral: Option<String>,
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

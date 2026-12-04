//! The steering operations' requests: training a direction, choosing one,
//! scoring one, generating with one, and reading raw representations.

use wisent_errors::Fallible as Result;
use dane::FromData;

use super::{ModelRequest, Validate, defaults::*, require};
use ster::failures::request::unpaired;

/// What a request's `pairs` field holds.
const PAIRS: &str = "the path of a pair set";
/// What a request's `vector` field holds.
const ARTIFACT: &str = "the path of a steering artifact";
/// What a request's `output` field holds where it writes an artifact.
const ARTIFACT_OUT: &str = "the path the steering artifact is written to";
use ster::{ChatChoice, Precision, TrainingMethod};
use ster::representation::Settings;
use ster::workflow::{Position, Reading};

/// The estimator settings a request names, each left out at the default
/// `--pca-iterations`, `--logistic-steps`, `--logistic-learning-rate` and
/// `--logistic-l2` state; `ldaShrinkage` has none.
#[derive(Debug, Default, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct EstimatorRequest {
    #[data(default)]
    pub(in crate::request) pca_iterations: Option<usize>,
    #[data(default)]
    pub(in crate::request) logistic_steps: Option<usize>,
    #[data(default)]
    pub(in crate::request) logistic_learning_rate: Option<f32>,
    #[data(default)]
    pub(in crate::request) logistic_l2: Option<f32>,
    #[data(default)]
    pub(in crate::request) lda_shrinkage: Option<f64>,
}

impl EstimatorRequest {
    pub(in crate::request) fn settings(&self) -> Settings {
        let defaults = Settings::default();
        Settings {
            // fallback: a setting not given keeps its default
            pca_iterations: self.pca_iterations.unwrap_or(defaults.pca_iterations),
            logistic_steps: self.logistic_steps.unwrap_or(defaults.logistic_steps),
            logistic_learning_rate: self.logistic_learning_rate.unwrap_or(defaults.logistic_learning_rate),
            logistic_l2: self.logistic_l2.unwrap_or(defaults.logistic_l2),
            lda_shrinkage: self.lda_shrinkage,
        }
    }

    /// How a request reads at `position` (`last` when absent) and fits with
    /// these settings.
    pub(in crate::request) fn reading(&self, position: Option<&str>) -> Result<Reading> {
        Ok(Reading {
            // fallback: no position reads the last
            position: Position::parse(position.unwrap_or("last"))?,
            settings: self.settings(),
        })
    }
}

/// The strength selection a request's `strengths`, `batchSize`,
/// `maxSequence`, `neutral` and `neutralTokens` ask for, the neutral prompts
/// read; nothing without strengths. Their pairing was checked when the body
/// was validated.
pub(in crate::request) fn strength_options(
    strengths: Vec<f64>,
    batch: Option<usize>,
    max_sequence: Option<usize>,
    neutral: Option<&str>,
    neutral_tokens: Option<usize>,
) -> Result<Option<ster::tune::StrengthOptions>> {
    let (false, Some(batch), Some(max_sequence)) = (strengths.is_empty(), batch, max_sequence) else {
        return Ok(None);
    };
    let neutral = match (neutral, neutral_tokens) {
        (Some(path), Some(tokens)) => {
            let set = ster::PromptSet::load(std::path::Path::new(path))?;
            set.text_only("measure a strength's side effects on")?;
            Some(ster::tune::Neutral { prompts: set.prompts, tokens })
        }
        _ => None,
    };
    let options = ster::tune::StrengthOptions { strengths, batch, max_sequence, neutral };
    options.check()?;
    Ok(Some(options))
}

/// Refuses `neutral` without `neutralTokens` and the other way round.
fn check_neutral(neutral: Option<&str>, neutral_tokens: Option<usize>) -> Result<()> {
    use ster::failures::{refuse, tune::strength::NEUTRAL_UNPAIRED};
    match (neutral, neutral_tokens) {
        (Some(_), None) => Err(refuse(&NEUTRAL_UNPAIRED, &[("given", "neutral"), ("missing", "neutralTokens")])),
        (None, Some(_)) => Err(refuse(&NEUTRAL_UNPAIRED, &[("given", "neutralTokens"), ("missing", "neutral")])),
        _ => Ok(()),
    }
}

mod artifacts;
mod features;
mod generation;
mod score;
mod training;

pub(in crate::request) use artifacts::{
    AblateRequest, CompareRequest, CurveRequest, InspectRequest, ProjectRequest,
};
pub(in crate::request) use features::{ItiRequest, SaeFeatureRequest, SaeRankRequest};
pub(in crate::request) use generation::GenerateRequest;
pub(in crate::request) use score::ScoreRequest;
pub(in crate::request) use training::{OptimizeRequest, TrainRequest};

#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct EvaluateRequest {
    #[data(flatten)]
    pub(in crate::request) model: ModelRequest,
    #[data(default)]
    pub(in crate::request) pairs: String,
    #[data(default)]
    pub(in crate::request) vector: String,
    /// It should match the run that trained the artifact for the same reason
    /// `precision` should.
    #[data(default = "default_chat_template")]
    pub(in crate::request) chat_template: ChatChoice,
    #[data(default = "default_precision")]
    pub(in crate::request) precision: Precision,
    /// Strengths to measure the artifact at, as `--strengths` takes them;
    /// empty measures none.
    #[data(default)]
    pub(in crate::request) strengths: Vec<f64>,
    /// Pairs per forward pass while measuring strengths; required with them.
    #[data(default)]
    pub(in crate::request) batch_size: Option<usize>,
    /// Longest pair side measured, in tokens; required with strengths.
    #[data(default)]
    pub(in crate::request) max_sequence: Option<usize>,
    /// A prompt set each strength is also measured on, as `--neutral`
    /// names it; required with `neutralTokens`.
    #[data(default)]
    pub(in crate::request) neutral: Option<String>,
    /// The tokens each neutral prompt is continued by; required with
    /// `neutral`.
    #[data(default)]
    pub(in crate::request) neutral_tokens: Option<usize>,
}

impl Validate for EvaluateRequest {
    fn validate(&self) -> Result<()> {
        const OPERATION: &str = "vector/evaluate";
        self.model.check(OPERATION)?;
        require(&self.pairs, OPERATION, "pairs", PAIRS, "--pairs")?;
        require(&self.vector, OPERATION, "vector", ARTIFACT, "--vector")?;
        check_strengths(OPERATION, &self.strengths, self.batch_size, self.max_sequence)?;
        check_neutral(self.neutral.as_deref(), self.neutral_tokens)
    }
}

/// Refuses `batchSize` or `maxSequence` without strengths, and strengths
/// without both.
fn check_strengths(operation: &str, strengths: &[f64], batch_size: Option<usize>, max_sequence: Option<usize>) -> Result<()> {
    if strengths.is_empty() {
        if let Some(batch) = batch_size {
            return Err(unpaired(operation, "batchSize", &batch.to_string(), "strengths"));
        }
        if let Some(longest) = max_sequence {
            return Err(unpaired(operation, "maxSequence", &longest.to_string(), "strengths"));
        }
        return Ok(());
    }
    let strengths = format!("{strengths:?}");
    if batch_size.is_none() {
        return Err(unpaired(operation, "strengths", &strengths, "batchSize"));
    }
    if max_sequence.is_none() {
        return Err(unpaired(operation, "strengths", &strengths, "maxSequence"));
    }
    Ok(())
}

#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct ExtractRequest {
    #[data(flatten)]
    pub(in crate::request) model: ModelRequest,
    #[data(default)]
    pub(in crate::request) input: String,
    #[data(default)]
    pub(in crate::request) output: String,
    #[data(default = "default_layers")]
    pub(in crate::request) layers: String,
    #[data(default = "default_chat_template")]
    pub(in crate::request) chat_template: ChatChoice,
    #[data(default = "default_precision")]
    pub(in crate::request) precision: Precision,
    /// `last` or `mean`, as `--position` takes it; absent is `last`.
    #[data(default)]
    pub(in crate::request) position: Option<String>,
}

impl Validate for ExtractRequest {
    fn validate(&self) -> Result<()> {
        self.model.check("extract")?;
        require(
            &self.input,
            "extract",
            "input",
            "the path of a prompt set ({\"prompts\": [...]})",
            "--input",
        )?;
        require(&self.output, "extract", "output", "the path the activations are written to", "--output")
    }
}

#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct ParityRequest {
    #[data(flatten)]
    pub(in crate::request) model: ModelRequest,
    /// The parity file `ster parity --input` reads.
    #[data(default)]
    pub(in crate::request) input: String,
    #[data(default = "default_precision")]
    pub(in crate::request) precision: Precision,
}

impl Validate for ParityRequest {
    fn validate(&self) -> Result<()> {
        self.model.check("parity")?;
        require(&self.input, "parity", "input", "the path of a parity records file", "--input")
    }
}

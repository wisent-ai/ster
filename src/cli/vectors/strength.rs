//! `ster vector evaluate --strengths` and `ster vector optimize
//! --strengths`: measuring how hard to push an artifact, and what each
//! strength does to neutral text.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use ster::{
    failures::{
        refuse,
        tune::strength::{NEUTRAL_UNPAIRED, SETTING_MISSING},
    },
    tune,
};

/// The flags that turn `ster vector evaluate` and `optimize` into a
/// strength selection as well.
#[derive(Debug, argumenty::Arguments)]
pub(super) struct StrengthArgs {
    /// Strengths to measure the artifact at, comma-separated. With them,
    /// the artifact is also scored on how each one moves the model's
    /// log-probability of every pair's positive side against its negative
    /// side, and one is picked.
    #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
    strengths: Vec<f64>,
    /// Pairs scored in one forward pass while measuring strengths; required
    /// with --strengths.
    #[arg(long, requires = "strengths")]
    batch_size: Option<usize>,
    /// The longest pair side, in tokens, that is measured; longer pairs are
    /// skipped and counted. Required with --strengths.
    #[arg(long, requires = "strengths")]
    max_sequence: Option<usize>,
    /// A prompt set ({"prompts": ["..."]}) each strength is also measured
    /// on: every prompt continued greedily by the unsteered model, and each
    /// strength's divergence from it over the continuation reported.
    #[arg(long, requires = "strengths")]
    neutral: Option<PathBuf>,
    /// The tokens each neutral prompt is continued by; required with
    /// --neutral.
    #[arg(long, requires = "strengths")]
    neutral_tokens: Option<usize>,
}

impl StrengthArgs {
    /// The strength selection these flags ask for, checked and its neutral
    /// prompts read before any pair or weight is read, or nothing when no
    /// strength was named.
    pub(super) fn options(self) -> Result<Option<tune::StrengthOptions>> {
        if self.strengths.is_empty() {
            return Ok(None);
        }
        let required = |value: Option<usize>, flag: &str| {
            value.ok_or_else(|| refuse(&SETTING_MISSING, &[("flag", flag)]))
        };
        let neutral = match (self.neutral, self.neutral_tokens) {
            (None, None) => None,
            (Some(_), None) => {
                return Err(refuse(&NEUTRAL_UNPAIRED, &[("given", "--neutral"), ("missing", "--neutral-tokens")]));
            }
            (None, Some(_)) => {
                return Err(refuse(&NEUTRAL_UNPAIRED, &[("given", "--neutral-tokens"), ("missing", "--neutral")]));
            }
            (Some(path), Some(tokens)) => {
                let set = ster::PromptSet::load(&path)?;
                set.text_only("measure a strength's side effects on")?;
                Some(tune::Neutral {
                    prompts: set.prompts,
                    tokens,
                })
            }
        };
        let options = tune::StrengthOptions {
            strengths: self.strengths,
            batch: required(self.batch_size, "batch-size")?,
            max_sequence: required(self.max_sequence, "max-sequence")?,
            neutral,
        };
        options.check()?;
        Ok(Some(options))
    }
}

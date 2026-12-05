//! The flags that say how pairs are read and fitted on: the iterative
//! estimators' settings, each with the default every release before them
//! fitted with, and the positions a read keeps.

use wisent_errors::Fallible as Result;
use ster::representation::Settings;
use ster::workflow::{Position, Reading};

/// The estimators' settings `vector train`, `optimize` and `curve` share.
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct SettingsArgs {
    /// Power iterations pca runs on the centred pair differences; 64 when
    /// left out.
    #[arg(long)]
    pca_iterations: Option<usize>,
    /// Gradient steps the logistic probe takes; 300 when left out.
    #[arg(long)]
    logistic_steps: Option<usize>,
    /// The logistic probe's first step size, decayed as rate / (1 + step /
    /// 100); 0.1 when left out.
    #[arg(long, allow_hyphen_values = true)]
    logistic_learning_rate: Option<f32>,
    /// The logistic probe's L2 penalty; 0.0001 when left out.
    #[arg(long, allow_hyphen_values = true)]
    logistic_l2: Option<f32>,
    /// The identity's weight added to the pooled covariance lda inverts, a
    /// number above 0; lda needs it, and has no default.
    #[arg(long, allow_hyphen_values = true)]
    lda_shrinkage: Option<f64>,
}

impl SettingsArgs {
    /// The settings these flags state, every one left out at its default.
    pub(in crate::cli) fn settings(&self) -> Settings {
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

    /// How a run reads at `position` and fits with these settings.
    pub(in crate::cli) fn reading(&self, position: &str) -> Result<Reading> {
        Ok(Reading {
            position: Position::parse(position)?,
            settings: self.settings(),
        })
    }
}

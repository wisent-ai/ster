//! The direction estimators `--method` names, the settings the iterative
//! ones run with, and the seed the one that draws its direction rather than
//! fitting it takes: `random`, the control a fitted direction is compared
//! against, a direction no pair informed.

use std::collections::BTreeMap;

use wisent_errors::Fallible as Result;
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use dane::FromData;

use crate::failures::{refuse, workflow::direction as causes};

/// A request body names it as the same word `--method` takes; an unknown one
/// is refused while the body is read, with the sentence `parse` writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromData)]
#[data(try_from = "String")]
pub enum TrainingMethod {
    Caa,
    Pca,
    Logistic,
    /// The element-wise median of the per-pair differences: contrastive
    /// activation addition that a few outlying pairs do not pull.
    Median,
    /// Fisher's linear discriminant: the mean difference through the
    /// inverse of the pooled within-side covariance, shrunk towards the
    /// identity by `--lda-shrinkage`.
    Lda,
    /// A seeded direction drawn uniformly over the sphere, read from no pair.
    Random,
}

impl TrainingMethod {
    /// Every method a pair set fits, in the order `vector optimize` ranks
    /// them; `lda` only with a shrinkage, which it needs.
    pub fn fitted(settings: &Settings) -> Vec<Self> {
        let mut methods = vec![Self::Caa, Self::Pca, Self::Logistic, Self::Median];
        if settings.lda_shrinkage.is_some() {
            methods.push(Self::Lda);
        }
        methods
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "caa" => Ok(Self::Caa),
            "pca" => Ok(Self::Pca),
            "logistic" => Ok(Self::Logistic),
            "median" => Ok(Self::Median),
            "lda" => Ok(Self::Lda),
            "random" => Ok(Self::Random),
            _ => Err(refuse(&causes::METHOD_UNKNOWN, &[("value", value)])),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Caa => "caa",
            Self::Pca => "pca",
            Self::Logistic => "logistic",
            Self::Median => "median",
            Self::Lda => "lda",
            Self::Random => "random",
        }
    }
}

impl TryFrom<String> for TrainingMethod {
    type Error = wisent_errors::Fault;
    fn try_from(value: String) -> Result<Self> {
        Self::parse(&value)
    }
}

/// What the iterative estimators run with. Each has a stated default — the
/// value every release before these settings fitted with, so an artifact
/// fitted without them is fitted as it always was — and every value a fit
/// used is written into the artifact's metadata. `lda` has none: its
/// shrinkage is the operator's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Power iterations `pca` runs on the centred differences.
    pub pca_iterations: usize,
    /// Gradient steps the `logistic` probe takes.
    pub logistic_steps: usize,
    /// The probe's first step size, decayed as `rate / (1 + step / 100)`.
    pub logistic_learning_rate: f32,
    /// The probe's L2 penalty on its weights.
    pub logistic_l2: f32,
    /// The identity's weight added to the pooled covariance `lda` inverts.
    pub lda_shrinkage: Option<f64>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            pca_iterations: Self::PCA_ITERATIONS,
            logistic_steps: Self::LOGISTIC_STEPS,
            logistic_learning_rate: Self::LOGISTIC_LEARNING_RATE,
            logistic_l2: Self::LOGISTIC_L2,
            lda_shrinkage: None,
        }
    }
}

impl Settings {
    /// The settings every release before these flags fitted with.
    pub const PCA_ITERATIONS: usize = 64;
    pub const LOGISTIC_STEPS: usize = 300;
    pub const LOGISTIC_LEARNING_RATE: f32 = 0.1;
    pub const LOGISTIC_L2: f32 = 1e-4;

    /// Refuses a setting no fit can run with, and `lda` asked for without
    /// its shrinkage; read before any model is loaded.
    pub fn check(&self, methods: &[TrainingMethod]) -> Result<()> {
        let invalid = |setting: &str, value: String, bound: &str| {
            refuse(&causes::SETTING_INVALID, &[("setting", setting), ("value", &value), ("bound", bound)])
        };
        if self.pca_iterations == 0 {
            return Err(invalid("--pca-iterations", "0".to_owned(), "a whole number of at least 1"));
        }
        if self.logistic_steps == 0 {
            return Err(invalid("--logistic-steps", "0".to_owned(), "a whole number of at least 1"));
        }
        if !(self.logistic_learning_rate.is_finite() && self.logistic_learning_rate > 0.0) {
            return Err(invalid(
                "--logistic-learning-rate",
                self.logistic_learning_rate.to_string(),
                "a finite number above 0",
            ));
        }
        if !(self.logistic_l2.is_finite() && self.logistic_l2 >= 0.0) {
            return Err(invalid("--logistic-l2", self.logistic_l2.to_string(), "a finite number of at least 0"));
        }
        match self.lda_shrinkage {
            Some(shrinkage) if !(shrinkage.is_finite() && shrinkage > 0.0) => {
                return Err(invalid("--lda-shrinkage", shrinkage.to_string(), "a finite number above 0"));
            }
            None if methods.contains(&TrainingMethod::Lda) => {
                return Err(refuse(&causes::SHRINKAGE_MISSING, &[]));
            }
            _ => {}
        }
        Ok(())
    }

    /// The settings `method` read, as an artifact's metadata records them.
    pub fn metadata(&self, method: TrainingMethod) -> BTreeMap<String, String> {
        let mut used = BTreeMap::new();
        match method {
            TrainingMethod::Pca => {
                used.insert("pca_iterations".to_owned(), self.pca_iterations.to_string());
            }
            TrainingMethod::Logistic => {
                used.insert("logistic_steps".to_owned(), self.logistic_steps.to_string());
                used.insert("logistic_learning_rate".to_owned(), self.logistic_learning_rate.to_string());
                used.insert("logistic_l2".to_owned(), self.logistic_l2.to_string());
            }
            TrainingMethod::Lda => {
                if let Some(shrinkage) = self.lda_shrinkage {
                    used.insert("lda_shrinkage".to_owned(), shrinkage.to_string());
                }
            }
            TrainingMethod::Caa | TrainingMethod::Median | TrainingMethod::Random => {}
        }
        used
    }
}

/// Refuses a `random` direction asked for without a seed, and a seed given to
/// a method that fits its direction from the pairs and would ignore it. A
/// command checks it before any model is loaded.
pub fn check_seed(method: TrainingMethod, seed: Option<u64>) -> Result<()> {
    match (method, seed) {
        (TrainingMethod::Random, None) => Err(refuse(&causes::SEED_MISSING, &[])),
        (TrainingMethod::Random, Some(_)) | (_, None) => Ok(()),
        (fitted, Some(seed)) => Err(refuse(
            &causes::SEED_UNUSED,
            &[("method", fitted.name()), ("seed", &seed.to_string())],
        )),
    }
}

/// The `random` direction at `layer`, `width` values wide: standard normal
/// draws, so once normalized like every fitted direction it points uniformly
/// over the sphere. One stream per seed is read layer after layer, so each
/// layer has its own direction, and one seed and one layer give the same
/// direction whichever other layers a run names.
pub(super) fn random_direction(width: usize, seed: Option<u64>, layer: usize) -> Result<Vec<f32>> {
    let Some(seed) = seed else {
        return Err(refuse(&causes::SEED_MISSING, &[]));
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let draw = || <StandardNormal as Distribution<f32>>::sample(&StandardNormal, &mut rng);
    let values: Vec<f32> = std::iter::repeat_with(draw)
        .skip(layer * width)
        .take(width)
        .collect();
    Ok(values)
}

//! AdamW's settings beside the learning rate, checked before a run steps.

use dane::Value;
use wisent_errors::Fallible as Result;

use crate::failures::{refuse, tune::settings::OPTIMIZER_SETTING};

/// AdamW's settings beside the learning rate (Loshchilov and Hutter, arXiv
/// 1711.05101): the decoupled weight decay, the two moments' decay rates and
/// the term that keeps the update's denominator off zero.
///
/// [`AdamSettings::STANDARD`] is what every run used before these were
/// flags — Candle's `ParamsAdamW::default()`, which is PyTorch's AdamW
/// default — so a run that names none trains exactly as it did, and the
/// report states the four values it trained with whichever way they came.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamSettings {
    pub weight_decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
}

impl AdamSettings {
    /// Candle's and PyTorch's AdamW defaults.
    pub const STANDARD: Self = Self {
        weight_decay: 0.01,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
    };

    /// Refuses a setting AdamW cannot step with, naming `subject`: a weight
    /// decay that is negative or not finite, a decay rate outside `[0, 1)`,
    /// or an epsilon that is not a finite number above zero.
    pub fn check(&self, subject: &str) -> Result<()> {
        let refused = |flag: &str, value: f64, bound: &str, example: &str| {
            refuse(
                &OPTIMIZER_SETTING,
                &[
                    ("subject", subject),
                    ("flag", flag),
                    ("value", &value.to_string()),
                    ("bound", bound),
                    ("example", example),
                ],
            )
        };
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(refused("weight-decay", self.weight_decay, "a finite number of at least 0", "0.01"));
        }
        for (flag, value, example) in [("adam-beta1", self.beta1, "0.9"), ("adam-beta2", self.beta2, "0.999")] {
            if !(value.is_finite() && (0.0..1.0).contains(&value)) {
                return Err(refused(flag, value, "a number from 0 up to but not including 1", example));
            }
        }
        if !(self.epsilon.is_finite() && self.epsilon > 0.0) {
            return Err(refused("adam-epsilon", self.epsilon, "a finite number above 0", "1e-8"));
        }
        Ok(())
    }

    /// The four values as a report and a fingerprint state them.
    pub fn value(&self) -> Value {
        dane::json!({
            "weight_decay": self.weight_decay,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
        })
    }
}

impl Default for AdamSettings {
    fn default() -> Self {
        Self::STANDARD
    }
}

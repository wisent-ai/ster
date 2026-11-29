//! What a preference run is asked for, what it reports back, and what a
//! checkpoint of it carries.

use std::collections::BTreeMap;

use wisent_errors::Fallible as Result;
use dane::{FromData, ToData};
use dane::Value;

use super::super::super::{checkpoint::Durable, preflight::Preflight, validation::{Validation, ValidationReport}};
use super::scoring::Summary;
use crate::artifact::PairSet;
use crate::failures::{
    refuse,
    tune::objectives::{
        BETA_UNUSABLE, IPO_PROMPT_ABSENT, LOSS_SETTING_MISSING, LOSS_SETTING_UNUSABLE,
        LOSS_SETTING_UNUSED, LOSS_UNKNOWN,
    },
};
use crate::lora;

/// How direct preference optimization names itself in what it says.
pub(super) const SUBJECT: &str = "direct preference optimization";

pub(super) mod loss;
use loss::{DpoLoss, LossSettings};

#[derive(Debug, Clone)]
pub struct DpoOptions {
    pub spec: lora::Spec,
    pub loss: DpoLoss,
    /// The settings only some losses read.
    pub settings: LossSettings,
    /// How hard the reference pulls back. Small beta lets the policy move far
    /// from the reference before the loss objects; the 0.1 default is the value
    /// the DPO paper reports across its settings.
    pub beta: f64,
    pub epochs: usize,
    pub learning_rate: f64,
    pub accumulation: usize,
    /// Pairs folded into one forward pass. A pair is two rows, so a batch of
    /// four pairs is a forward of eight sequences; one is the unbatched pass
    /// every run recorded before batching existed.
    pub batch: usize,
    pub warmup_steps: usize,
    /// The largest L2 norm one step's whole gradient keeps
    /// (`--max-grad-norm`); `None` steps every gradient unclipped.
    pub max_grad_norm: Option<f64>,
    pub max_sequence: usize,
    pub seed: u64,
    /// Where checkpoints are written and which one the run continues from.
    pub durable: Durable,
    /// What the run was started from beyond these options (model, revision,
    /// the digest of the pair set, encoding, precision); a checkpoint of a
    /// run with another fingerprint is refused.
    pub identity: BTreeMap<String, Value>,
    /// The held-out pairs scored during the run (`--eval-pairs`) and how
    /// often and to what end, when given.
    pub validation: Option<(PairSet, Validation)>,
}

impl DpoOptions {
    /// Refuses the settings no preference run can train with, before any
    /// model or data is read. DPO's loss is `-log σ(β · margin)`; at β = 0
    /// every pair's loss is the constant `log 2` and no gradient reaches the
    /// policy, so β must be a finite number above zero (Rafailov et al.,
    /// eq. 7): https://arxiv.org/abs/2305.18290
    pub fn check(&self) -> Result<()> {
        // A full-parameter run creates no adapter, so its spec names none.
        if !self.durable.full {
            self.spec.check()?;
        }
        self.preflight().check()?;
        if !(self.beta.is_finite() && self.beta > 0.0) {
            return Err(refuse(
                &BETA_UNUSABLE,
                &[("subject", SUBJECT), ("value", &self.beta.to_string())],
            ));
        }
        self.settings.check(self.loss, SUBJECT)?;
        Ok(())
    }

    /// The shared checks, in direct preference optimization's words.
    pub(super) fn preflight(&self) -> Preflight<'static> {
        Preflight {
            subject: SUBJECT,
            unit: "pair",
            pass: "epoch",
            noun: "adapter tensors",
            epochs: self.epochs,
            accumulation: self.accumulation,
            batch: Some(self.batch),
            learning_rate: self.learning_rate,
            max_sequence: self.max_sequence,
            max_grad_norm: self.max_grad_norm,
        }
    }

    /// Everything a resumed run must share with the run that wrote the
    /// checkpoint.
    pub(super) fn fingerprint(&self) -> BTreeMap<String, Value> {
        let mut fingerprint = self.identity.clone();
        let targets: Vec<&str> = self
            .spec
            .targets
            .iter()
            .map(|target| target.name())
            .collect();
        let options = [
            ("objective", Value::from("dpo")),
            ("loss", Value::from(self.loss.name())),
            ("beta", Value::from(self.beta)),
            ("rank", Value::from(self.spec.rank)),
            ("alpha", Value::from(self.spec.alpha)),
            ("targets", Value::from(targets)),
            ("layers", Value::from(self.spec.layers.clone())),
            ("epochs", Value::from(self.epochs)),
            ("learning_rate", Value::from(self.learning_rate)),
            ("accumulation", Value::from(self.accumulation)),
            ("batch", Value::from(self.batch)),
            ("warmup_steps", Value::from(self.warmup_steps)),
            ("max_sequence", Value::from(self.max_sequence)),
            ("max_grad_norm", Value::from(self.max_grad_norm)),
            ("seed", Value::from(self.seed)),
        ];
        fingerprint.extend(
            options
                .into_iter()
                .map(|(field, value)| (field.to_owned(), value)),
        );
        self.spec.note_variant(&mut fingerprint);
        // Only a run that trains the image path states it, so a text run's
        // checkpoints resume as they did.
        if let Some(vision) = self.spec.vision {
            fingerprint.insert("train_vision".to_owned(), Value::from(vision.name()));
        }
        // Only a loss that reads a setting states it, so a DPO or IPO run's
        // checkpoints resume as they did.
        let settings = [
            ("gamma", self.settings.gamma),
            ("lambda", self.settings.lambda),
            ("desirable_weight", self.settings.desirable_weight),
            ("undesirable_weight", self.settings.undesirable_weight),
        ];
        for (field, value) in settings {
            if let Some(value) = value {
                fingerprint.insert(field.to_owned(), Value::from(value));
            }
        }
        fingerprint
    }
}

pub(super) mod report;

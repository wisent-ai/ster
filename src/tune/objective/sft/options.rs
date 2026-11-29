//! What a supervised fine-tuning run is given and what it reports, and the
//! fingerprint a checkpoint of it carries.

use std::collections::BTreeMap;

use dane::{FromData, ToData};
use dane::Value;

use super::super::super::{checkpoint::Durable, examples::ExampleSet, preflight::Preflight, validation::{Validation, ValidationReport}};
use crate::chat::ReasoningLoss;
use crate::lora;

/// How supervised fine-tuning names itself in what it says.
pub(super) const SUBJECT: &str = "supervised fine-tuning";

#[derive(Debug, Clone)]
pub struct SftOptions {
    pub spec: lora::Spec,
    pub epochs: usize,
    pub learning_rate: f64,
    pub accumulation: usize,
    /// Examples folded into one forward pass. One is the unbatched pass every
    /// run recorded before batching existed.
    pub batch: usize,
    pub warmup_steps: usize,
    /// The largest L2 norm one step's whole gradient keeps
    /// (`--max-grad-norm`); `None` steps every gradient unclipped.
    pub max_grad_norm: Option<f64>,
    pub max_sequence: usize,
    pub seed: u64,
    /// Where checkpoints are written and which one the run continues from.
    pub durable: Durable,
    /// What the run was started from, beyond these options: the model and
    /// its revision, the digest of the examples, the encoding and precision.
    /// A checkpoint of a run with another fingerprint is refused.
    pub identity: BTreeMap<String, Value>,
    /// Whether a conversation's reasoning is a target
    /// (`--reasoning-loss`); `keep` makes it one.
    pub reasoning_loss: ReasoningLoss,
    /// The held-out examples scored during the run (`--eval-examples`) and
    /// how often and to what end, when given.
    pub validation: Option<(ExampleSet, Validation)>,
    /// The width of a packed row (`--pack`): each forward's examples laid
    /// end to end in as few rows of at most this many tokens as they fill,
    /// each attending only within itself; `None` reads one example a row.
    pub pack: Option<usize>,
}

#[derive(Debug, Clone, ToData)]
pub struct SftReport {
    pub examples: usize,
    pub trained_examples: usize,
    pub skipped_long: usize,
    pub epochs: usize,
    pub steps: usize,
    pub trainable_tensors: usize,
    pub trainable_parameters: usize,
    pub first_loss: f32,
    pub final_loss: f32,
    pub mean_final_epoch_loss: f32,
    pub rank: usize,
    pub alpha: f64,
    pub targets: Vec<String>,
    pub layers: Vec<usize>,
    pub learning_rate: f64,
    pub accumulation: usize,
    pub batch: usize,
    /// The step the run continued from, when it was resumed.
    pub resumed_from: Option<usize>,
    /// The steps after which a checkpoint was written.
    pub checkpoints: Vec<usize>,
    /// The held-out scores, when the run was given a held-out set; absent
    /// otherwise, so a report without one reads as it always has.
    #[data(skip_serializing_if = "Option::is_none")]
    pub validation: Option<ValidationReport>,
}

/// What the loop keeps for its report, and what a checkpoint carries of it.
#[derive(Debug, Clone, Default, ToData, FromData)]
pub(super) struct Running {
    pub first_loss: Option<f32>,
    pub final_loss: Option<f32>,
    /// The summed loss and the examples of every step of the current epoch.
    pub epoch_losses: Vec<f64>,
    pub epoch_units: Vec<usize>,
    /// The mean loss of every finished epoch.
    pub epoch_means: Vec<f32>,
}

impl SftOptions {
    /// Refuses the settings no supervised run can train with, before any
    /// model or data is read.
    pub fn check(&self) -> wisent_errors::Fallible<()> {
        // A full-parameter run creates no adapter, so its spec names none.
        if !self.durable.full {
            self.spec.check()?;
        }
        self.preflight().check()?;
        // A row narrower than the longest example the run may read could
        // not hold it.
        if let Some(pack) = self.pack.filter(|pack| *pack < self.max_sequence) {
            return Err(crate::failures::refuse(
                &crate::failures::tune::settings::PACK_NARROW,
                &[("pack", &pack.to_string()), ("max", &self.max_sequence.to_string())],
            ));
        }
        Ok(())
    }

    /// The shared checks, in supervised fine-tuning's words.
    pub(super) fn preflight(&self) -> Preflight<'static> {
        Preflight {
            subject: SUBJECT,
            unit: "example",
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
            ("objective", Value::from("sft")),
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
        // fingerprint, and the checkpoints it resumes, are what they were.
        if let Some(vision) = self.spec.vision {
            fingerprint.insert("train_vision".to_owned(), Value::from(vision.name()));
        }
        // Likewise only a run that masks reasoning states it.
        if self.reasoning_loss != ReasoningLoss::Keep {
            fingerprint.insert("reasoning_loss".to_owned(), Value::from(self.reasoning_loss.name()));
        }
        // Likewise only a packed run states its row width.
        if let Some(pack) = self.pack {
            fingerprint.insert("pack".to_owned(), Value::from(pack));
        }
        fingerprint
    }
}

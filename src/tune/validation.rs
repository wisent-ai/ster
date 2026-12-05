//! Scoring a held-out set while a run trains, and keeping the weights that
//! scored best.
//!
//! A run given a held-out set (`--eval-examples` for supervised fine-tuning
//! and distillation, `--eval-pairs` for preference optimization) scores it
//! every `--eval-every` optimizer steps and after the last step, through the
//! same weights the step left. With `--keep best` the trainable tensors are
//! copied whenever the held-out loss is the lowest yet, and put back before
//! the artifact is written, so the run writes the weights of its best step
//! rather than its last — early stopping without a stopping rule to tune,
//! since every step still runs and only the choice of what to keep changes.
//!
//! A resumed run scores from where it continues; the best it keeps is the
//! best of the steps scored in the process that writes the artifact.

use std::num::NonZeroUsize;
use std::sync::PoisonError;

use wisent_errors::Fallible as Result;
use tensory::Tensor;
use neurony::VarMap;
use dane::ToData;

use crate::failures::{refuse, tune::settings::{KEEP_UNKNOWN, VALIDATION_UNPAIRED}};
use crate::workflow;

/// Which weights a validated run writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Keep {
    /// The weights the last step left, as every run without a held-out set.
    Last,
    /// The weights of the step whose held-out loss was lowest.
    Best,
}

impl Keep {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "last" => Ok(Self::Last),
            "best" => Ok(Self::Best),
            _ => Err(refuse(&KEEP_UNKNOWN, &[("value", value)])),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Last => "last",
            Self::Best => "best",
        }
    }
}

/// How often the held-out set is scored, and which weights are kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Validation {
    pub every: NonZeroUsize,
    pub keep: Keep,
}

impl Validation {
    /// The validation `set` (the flag naming the held-out file, given or
    /// not), `every` and `keep` ask for: none when neither the set nor the
    /// interval is given, refused when one comes without the other or
    /// `--keep best` comes without them.
    pub fn read(set: (&str, bool), every: Option<NonZeroUsize>, keep: Option<&str>) -> Result<Option<Self>> {
        let (flag, given) = set;
        let unpaired = |given: &str, missing: &str| {
            refuse(&VALIDATION_UNPAIRED, &[("given", given), ("missing", missing), ("set", flag)])
        };
        let keep = keep.map(Keep::parse).transpose()?;
        match (given, every) {
            (true, Some(every)) => Ok(Some(Self {
                every,
                // fallback: a validated run that names no --keep writes its last step, as every run did.
                keep: keep.unwrap_or(Keep::Last),
            })),
            (true, None) => Err(unpaired(flag, "--eval-every")),
            (false, Some(_)) => Err(unpaired("--eval-every", flag)),
            (false, None) => match keep {
                Some(Keep::Best) => Err(unpaired("--keep best", flag)),
                _ => Ok(None),
            },
        }
    }
}

/// One scoring of the held-out set.
#[derive(Debug, Clone, ToData)]
pub struct Evaluation {
    pub step: usize,
    pub loss: f64,
}

/// What a validated run reports of its held-out set.
#[derive(Debug, Clone, ToData)]
pub struct ValidationReport {
    pub every: usize,
    pub keep: String,
    pub evaluations: Vec<Evaluation>,
    pub best_step: Option<usize>,
    pub best_loss: Option<f64>,
    /// The step whose weights the run wrote.
    pub kept_step: usize,
}

/// The held-out scores of one run, and the copy of its best weights.
pub(crate) struct Tracker {
    validation: Validation,
    total: usize,
    evaluations: Vec<Evaluation>,
    best: Option<(usize, f64, Vec<(String, Tensor)>)>,
}

impl Tracker {
    /// A tracker of `validation` over a run of `total` steps.
    pub(crate) fn new(validation: Validation, total: usize) -> Self {
        Self { validation, total, evaluations: Vec::new(), best: None }
    }

    /// Whether the held-out set is scored after step `step` (counted from 1):
    /// every `every` steps, and after the last.
    pub(crate) fn due(&self, step: usize) -> bool {
        step % self.validation.every.get() == 0 || step == self.total
    }

    /// Records `loss`, the held-out loss after `step`, and with `--keep best`
    /// copies the trainable tensors of `varmap` when it is the lowest yet.
    pub(crate) fn record(&mut self, step: usize, loss: f64, varmap: &VarMap) -> Result<()> {
        workflow::progress(format!("step {step} held-out loss {loss:.4}"));
        self.evaluations.push(Evaluation { step, loss });
        let better = self.best.as_ref().is_none_or(|(_, best, _)| loss < *best);
        if self.validation.keep == Keep::Best && better {
            // fallback: a lock poisoned by a panicking holder still holds whole tensors
            let data = varmap.data().lock().unwrap_or_else(PoisonError::into_inner);
            let copies = data
                .iter()
                .map(|(name, variable)| Ok((name.clone(), variable.as_tensor().copy()?)))
                .collect::<Result<Vec<_>>>()?;
            self.best = Some((step, loss, copies));
        } else if better {
            self.best = Some((step, loss, Vec::new()));
        }
        Ok(())
    }

    /// The report, after putting the best step's tensors back into `varmap`
    /// when `--keep best` asked for them; `last` is the run's last step.
    pub(crate) fn finish(self, varmap: &VarMap, last: usize) -> Result<ValidationReport> {
        let kept_step = match (&self.best, self.validation.keep) {
            (Some((step, _, copies)), Keep::Best) => {
                // fallback: a lock poisoned by a panicking holder still holds whole tensors
                let data = varmap.data().lock().unwrap_or_else(PoisonError::into_inner);
                for (name, copy) in copies {
                    // `copies` were taken from this map's own variables.
                    data.get(name).expect("a copied tensor names a variable of the map").set(copy)?;
                }
                workflow::progress(format!("kept the weights of step {step}, the lowest held-out loss"));
                *step
            }
            _ => last,
        };
        Ok(ValidationReport {
            every: self.validation.every.get(),
            keep: self.validation.keep.name().to_owned(),
            best_step: self.best.as_ref().map(|(step, _, _)| *step),
            best_loss: self.best.as_ref().map(|(_, loss, _)| *loss),
            evaluations: self.evaluations,
            kept_step,
        })
    }
}

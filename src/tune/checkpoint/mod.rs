//! A posttraining run's durable state, so a run that stops loses nothing.
//!
//! Every objective steps the same [`optimizer::AdamW`], and every objective
//! can write, at the steps the operator names, what it needs to continue:
//! the trained tensors, both AdamW moments of each, the learning rate of
//! every step taken, the position in the run, the objective's running report
//! fields, and a fingerprint of everything the run was started from (model,
//! revision, objective, its options and adapter spec, a digest of its data,
//! the seed). A resumed run reads them back and refuses a fingerprint that
//! differs from the run being started, naming each field with both values:
//! continuing a run from another run's state would produce an adapter no
//! single run produced.
//!
//! A checkpoint is written under a unique attempt name and only then renamed
//! into place; `latest` names the newest finished one and is itself replaced
//! by rename. A stop after the directory rename but before pointer publication
//! may leave an unreferenced attempt, which must not prevent the same step
//! from being saved again. Once the new one is named, its predecessor is removed.
//!
//! A run shared by several ranks is checkpointed by rank 0 alone, every
//! tensor and moment put back together whole from the ranks' slices and
//! shards, or with `--sharded-checkpoint` by every rank, each writing what
//! it holds beside a manifest rank 0 writes; either holds the f32 master
//! weights. Its fingerprint records the world size and how the weights are
//! split and sharded ([`MESH_FIELDS`]). A whole checkpoint holds every tensor
//! whole, so it resumes on any mesh, each rank cutting its own piece as it
//! reads: there those fields are only told, never compared. A sharded one
//! resumes only on the mesh it was written on. Every rank reads the
//! checkpoint `--resume` names, so its directory is one every rank reaches
//! at that path.
//!
//! A run given no `--checkpoint` checkpoints into its own directory under
//! `~/.ster/runs/` after the first step that ends 30 minutes of work past
//! the last one ([`Cadence::Working`]), unless `--no-checkpoint` says it
//! keeps nothing; each finished checkpoint is also sent off the host
//! (offsite.rs).

mod clip;
mod offsite;
pub(crate) mod optimizer;
mod resume;
mod save;

use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wisent_errors::Fallible as Result;
use skarbiec_crypto::sha::{blake2b, hex};
use dane::{FromData, ToData};
use dane::Value;

use crate::failures::{
    refuse,
    tune::{
        resume::{EPOCH_LOSSLESS, POSITION_PAST_PASS, RUN_LOSSLESS, RUNNING_FOREIGN},
        run::DATA_UNREADABLE,
        settings::OPTIMIZER_SETTING,
    },
};

/// What a checkpoint's state file says it is, so a directory of something
/// else is refused rather than read.
const KIND: &str = "ster tune checkpoint";
const STATE: &str = "state.json";
const TENSORS: &str = "tensors.safetensors";
const LATEST: &str = "latest";

/// The fingerprint fields that say how a run was split across ranks. A whole
/// checkpoint resumes on any mesh, so they bind only a sharded one.
const MESH_FIELDS: [&str; 3] = ["world_size", "tensor_parallel", "shard_parameters"];

/// How often a run checkpoints: every so many steps (`--checkpoint-every`),
/// or after the first step that ends this much work past the last
/// checkpoint, or past the start for the first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Cadence {
    Steps(NonZeroUsize),
    Working(Duration),
}

impl Cadence {
    /// The work a run given no `--checkpoint` loses at most when it stops:
    /// 30 minutes, the operator's bound on what a stopped run may lose.
    pub const DEFAULT: Self = Self::Working(Duration::from_secs(30 * 60));
}

/// The directory a run given no `--checkpoint` checkpoints into:
/// `~/.ster/runs/<id>`, the id the run's start in seconds since the epoch
/// and its process, so two runs started on one host never share it.
pub fn default_directory() -> PathBuf {
    // fallback: a clock set before 1970 names the run by its process alone.
    let started = SystemTime::now().duration_since(UNIX_EPOCH).map(|since| since.as_secs()).unwrap_or_default();
    // fallback: a process with no HOME keeps its runs under the working directory, as a relative ~ would.
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    home.join(concat!(".", crate::own_id!())).join("runs").join(format!("{started}-{}", std::process::id()))
}

/// Where and how often the operator asked for checkpoints, the checkpoint
/// to continue from, and the ranks the run's state is shared by, as `ster
/// tune train` was given them.
#[derive(Debug, Clone, Default)]
pub struct Durable {
    pub checkpoint: Option<(PathBuf, Cadence)>,
    /// When the run last wrote a checkpoint, or started: what a
    /// [`Cadence::Working`] counts from. Unset, the first step asked starts it.
    pub since: Arc<Mutex<Option<Instant>>>,
    pub resume: Option<PathBuf>,
    /// The processes the run is shared by: every rank steps the same
    /// weights, and rank 0 alone writes checkpoints.
    pub world: crate::distributed::World,
    /// Whether the run trains every base weight (`--full`) rather than
    /// adapters; across several ranks it shards the optimizer's moments.
    pub full: bool,
    /// Whether every rank writes its own part of each checkpoint
    /// (`--sharded-checkpoint`) rather than rank 0 the whole of it.
    pub sharded_checkpoint: bool,
    /// AdamW's settings beside the learning rate.
    pub adam: AdamSettings,
}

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

/// Where a run stands after a step: the pass it is in, the steps taken in
/// all, the steps taken in this pass, and what the objective keeps running
/// for its report (loss sums, the first loss).
#[derive(Debug, Clone, ToData, FromData, PartialEq)]
pub struct Position {
    pub pass: usize,
    pub step: usize,
    pub within: usize,
    pub running: Value,
}

impl Position {
    /// The refusal `cause` of a resumed `objective` run whose checkpoint
    /// records this position, with `values` its sentence names beside the
    /// objective and the position.
    fn refusal(
        &self,
        cause: &'static wisent_errors::Cause,
        objective: &str,
        values: &[(&str, &str)],
    ) -> wisent_errors::Fault {
        let position = format!(
            "pass {}, step {}, {} steps into the pass",
            self.pass, self.step, self.within
        );
        let mut all = vec![("objective", objective), ("position", position.as_str())];
        all.extend_from_slice(values);
        refuse(cause, &all)
    }

    /// The steps of this pass a resumed run still has to take, of `plans`.
    pub(crate) fn remaining<'a, T>(&self, plans: &'a [T], objective: &str) -> Result<&'a [T]> {
        plans.get(self.within..).ok_or_else(|| {
            self.refusal(
                &POSITION_PAST_PASS,
                objective,
                &[
                    ("within", &self.within.to_string()),
                    ("pass", &self.pass.to_string()),
                    ("steps", &plans.len().to_string()),
                ],
            )
        })
    }

    /// The running report `objective` keeps, as the checkpoint carries it.
    pub(crate) fn running<T: FromData>(&self, objective: &str) -> Result<T> {
        dane::from_value(self.running.clone()).map_err(|error| {
            self.refusal(&RUNNING_FOREIGN, objective, &[("error", &error.to_string())])
        })
    }

    /// The refusal of a resumed run at the end of `epoch` whose running
    /// report records no step of it, which only a checkpoint can bring about.
    pub(crate) fn epoch_lossless(&self, objective: &str, epoch: usize) -> wisent_errors::Fault {
        self.refusal(&EPOCH_LOSSLESS, objective, &[("epoch", &epoch.to_string())])
    }

    /// The refusal of a run that ends with no loss to report, which only a
    /// resumed run can: one that was not resumed takes a step in every pass,
    /// because `Preflight::check` refuses `self.epochs == 0`, the encoders
    /// refuse `if encoded.is_empty()` (src/tune/data/encode.rs) and `batch::plan`
    /// cuts a non-empty order with `order.chunks(batch * accumulation)`,
    /// which yields at least one step and never an empty one.
    pub(crate) fn unreported(resumed: Option<&Self>, objective: &str) -> wisent_errors::Fault {
        resumed
            .expect("a run that was not resumed takes a step in every pass")
            .refusal(&RUN_LOSSLESS, objective, &[])
    }
}

#[derive(ToData, FromData)]
struct State {
    kind: String,
    written_by: String,
    fingerprint: BTreeMap<String, Value>,
    position: Position,
    rates: Vec<f64>,
}

/// A digest of a data file a run trains on, for its fingerprint.
pub fn digest(path: &Path) -> Result<String> {
    let bytes = fs::read(path).map_err(|error| {
        refuse(
            &DATA_UNREADABLE,
            &[
                ("path", &path.display().to_string()),
                ("state", &crate::failures::file::state(path)),
                ("kind", &format!("{:?}", error.kind())),
                ("error", &error.to_string()),
            ],
        )
    })?;
    Ok(hex(blake2b::<64>(&bytes)))
}

/// What a run was started from beyond its objective's options: the model,
/// its revision, the digest of every data file it trains on, and how its
/// text was encoded and its weights mapped. The CLI and the request API
/// build it the same way, so a run started from one resumes from the other.
pub fn identity(
    model: &str,
    revision: Option<&str>,
    data: &[(&str, &Path)],
    encoding: Value,
    precision: Value,
) -> Result<BTreeMap<String, Value>> {
    let mut identity = BTreeMap::from([
        ("model".to_owned(), Value::from(model)),
        ("revision".to_owned(), Value::from(revision)),
        ("encoding".to_owned(), encoding),
        ("precision".to_owned(), precision),
    ]);
    for (name, path) in data {
        identity.insert(format!("{name}_digest"), Value::from(digest(path)?));
    }
    Ok(identity)
}

impl Durable {
    /// Whether a checkpoint is due after step `step`. By working time, rank
    /// 0's clock decides and every rank is told, so all of them take part in
    /// the same checkpoints; every rank calls it after every step.
    pub fn due(&self, step: usize) -> Result<bool> {
        let span = match &self.checkpoint {
            None => return Ok(false),
            Some((_, Cadence::Steps(every))) => return Ok(step.is_multiple_of(every.get())),
            Some((_, Cadence::Working(span))) => *span,
        };
        // fallback: a lock poisoned by a panicking holder still holds the last instant written
        let mut since = self.since.lock().unwrap_or_else(PoisonError::into_inner);
        let elapsed = since.get_or_insert_with(Instant::now).elapsed() >= span;
        let due = if self.world.is_single() {
            elapsed
        } else {
            let phase = format!("agreeing whether a checkpoint is due after step {step}");
            self.world.broadcast_text(if elapsed { "due" } else { "not" }.to_owned(), &phase)? == "due"
        };
        if due {
            *since = Some(Instant::now());
        }
        Ok(due)
    }
}

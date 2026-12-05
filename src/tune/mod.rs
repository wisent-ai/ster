//! tune.rs — training the only weights Ster owns.
//!
//! Everything else in Ster is forward-only: it reads hidden states, fits a
//! direction over them, and adds that direction back during decode. Nothing
//! there needs a gradient with respect to a weight. This module is the one
//! place that does.
//!
//! It is a root, not an objective. Each objective is a sibling file that owns
//! only its own loss, options and report — [`sft`] a masked next-token
//! cross-entropy, [`dpo`] the preference losses, [`reward`] a Bradley-Terry
//! head, [`grpo`] a group-relative policy gradient — and everything more than
//! one of them needs lives here: the preflight checks, the input formats, the
//! tokenizers, the log-probability readers, the softplus and the learning-rate
//! schedule. None of the four is privileged; they are re-exported flat, so a
//! caller writes `tune::sft` and `tune::grpo` side by side and the file split
//! stays an implementation detail.
//!
//! Two properties hold across all four and are structural rather than
//! conventional:
//!
//! * **Only what the run created trains, unless the run says `--full`.**
//!   `Runtime::load_trainable` maps the base weights read-only and registers
//!   nothing but the low-rank pairs in the `VarMap`; a reward run adds its
//!   scalar head to that same map. The optimizer is constructed from
//!   `varmap.all_vars()`, so there is no base weight it could reach even if a
//!   loss asked for one. A full-parameter run (`Runtime::load_full_at`)
//!   registers every base weight in the map instead, and nothing else.
//! * **The frozen reference is free.** Because `B` starts at zero, the base
//!   weights *are* the model every adapter started as. Any objective that needs
//!   a reference — the preference losses, the policy gradient's KL — gets it by
//!   skipping the adapters for one pass rather than by loading a second
//!   checkpoint. A full-parameter run has no adapters to skip: direct
//!   preference optimization scores its reference before the first step, and
//!   the policy gradient's KL is refused with `--full`.
//!
//! Every objective trains data-parallel across the ranks `Durable::world`
//! names (src/distributed): `run` deals each step's batch out among them and
//! the optimizer averages their gradients.
//!
//! The four objectives live in `objective`, the two operations that read or
//! rewrite a trained adapter live in `artifact`, and what more than one of
//! them needs is here and in `preflight`, `examples`, `batch` and `run`, the
//! last the steps of a training loop that do not depend on its objective.

mod artifact;
mod batch;
mod checkpoint;
#[path = "data/encode.rs"]
mod encode;
#[path = "data/examples.rs"]
mod examples;
#[path = "data/imported.rs"]
mod imported;
mod objective;
mod preflight;
mod run;
mod validation;

pub use validation::{Evaluation, Keep, Validation, ValidationReport};

pub use artifact::{
    AblationReport, EvaluateOptions, EvaluateReport, EvaluatedExample, ExportReport, ImportReport,
    MergeReport, ablate, evaluate, export_peft, import_peft, merge, warn_on_provenance,
};
pub use checkpoint::{AdamSettings, Cadence, Durable, Position, default_directory, digest, identity};
pub(crate) use artifact::{read_tensors, write_checkpoint};
pub use examples::{Example, ExampleSet};
pub use objective::{
    AdvantageScale, Aggregate, BipoOptions, BipoReport, Clip, DecideOptions as DecideTuneOptions,
    DecideReport, DpoLoss, DpoOptions, DpoReport, Environment, GrpoIteration, GrpoOptions, LossSettings,
    GrpoReport, Objective, Partner, Play, Ratio, ReferenceSource, Resample, Reward, RewardHead,
    RewardModel, RewardOptions, RewardReport, RolloutSettings, Rollout, Servers, SftOptions,
    SftReport, StrengthCandidate, Neutral, NeutralReport,
    StrengthOptions, StrengthReport, UserSimulator, bipo, decide, dpo, grpo, reward, rollout, sft,
    strengths,
};
pub use objective::{ReftOptions, ReftReport, check_reft, reft};

use crate::lora;

/// Linear warmup for `warmup` steps, then cosine decay from `base` to zero
/// over whatever steps remain: the schedule of SGDR (Loshchilov and Hutter,
/// 2017, with its minimum at zero) and of Hugging Face's
/// `get_cosine_schedule_with_warmup`, so a run's learning rate is one a
/// reader can reproduce from the paper rather than from a floor Ster chose.
///
/// `step` is the number of steps already taken. Warmup counts the step being
/// taken as well, `base · (step + 1) / warmup`, written as its two terms, so
/// that the very first step is not taken at a zero learning rate, which
/// would waste the one step whose gradient is largest. The decay's half
/// cosine `(1 + cos πp) / 2` is written as `cos²(πp/2)`, the same value.
fn schedule(base: f64, step: usize, total: usize, warmup: usize) -> f64 {
    if step < warmup {
        return base * step as f64 / warmup as f64 + base / warmup as f64;
    }
    let decaying = total.saturating_sub(warmup);
    if decaying == 0 {
        return base;
    }
    // Progress over the decay counts the steps taken, as Hugging Face's does,
    // so the last step still learns and only the step after it would be zero.
    let elapsed = (step - warmup).min(decaying);
    let progress = elapsed as f64 / decaying as f64;
    let half = (std::f64::consts::FRAC_PI_2 * progress).cos();
    base * half * half
}

// MARK: - Inspection

/// The adapter equivalent of `workflow::artifact_summary`: everything the
/// artifact knows about itself, including the shape of every tensor it
/// carries, without loading a model. Auditing which layers and projections an
/// adapter touches should not cost a multi-gigabyte mmap.
pub fn inspect(artifact: &lora::Artifact) -> dane::Value {
    // `Artifact::scale` is the same ratio, but a file this inspector did not
    // produce may name a rank of zero, and then it has no scale at all, which
    // is said as null rather than as a number.
    let scale = (artifact.rank != 0).then(|| artifact.scale());
    let mut adapter = dane::json!({
        "schema_version": artifact.schema_version,
        "product": artifact.product,
        "kind": artifact.kind.name(),
        "model": artifact.model,
        "model_revision": artifact.model_revision,
        "rank": artifact.rank,
        "alpha": artifact.alpha,
        "scale": scale,
        "targets": artifact.targets.iter().map(|target| target.name()).collect::<Vec<_>>(),
        "layers": artifact.layers,
        "hidden_size": artifact.hidden_size,
        "tensors": artifact.tensors.iter().map(|(name, tensor)| dane::json!({
            "name": name,
            "shape": tensor.dims(),
        })).collect::<Vec<_>>(),
        "train": artifact.train,
    });
    // A variant is said only when it is on, as the sidecar says it, so the
    // inspection of a plain adapter reads as it always has.
    if let dane::Value::Object(fields) = &mut adapter {
        for (field, on) in [("rank_stabilized", artifact.rank_stabilized), ("decomposed", artifact.decomposed)] {
            if on {
                fields.insert(field.to_owned(), dane::Value::from(true));
            }
        }
    }
    dane::json!({ "adapter": adapter })
}

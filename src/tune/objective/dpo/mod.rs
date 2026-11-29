//! dpo.rs — direct preference optimization over a contrastive pair set.
//!
//! Supervised fine-tuning can only say "produce this". A preference set says
//! "prefer this over that", which is a different statement and needs a
//! different objective: raise the policy's log-probability of the chosen side
//! and lower it on the rejected side, both measured *relative to a frozen
//! reference* so the policy cannot win by becoming more confident about
//! everything at once.
//!
//! Three things about this implementation are decisions rather than details.
//!
//! * **The reference is this same model with the adapters switched off.**
//!   `Runtime::load_trainable` maps the base weights read-only and registers
//!   only the low-rank pairs, and `B` starts at zero, so the base *is* the
//!   model the policy was initialised as. [`Route::Base`] skips the update at
//!   every projection and reproduces it exactly. A second copy of the
//!   checkpoint would double the resident set to compute numbers these weights
//!   already hold.
//!
//! * **The reference is scored once for the whole run.** A frozen model cannot
//!   move, so its log-probability of a fixed sequence is a constant. Computing
//!   it in one pass up front costs a forward per side of every pair instead of
//!   one per side per epoch, and it means a run that is going to fail on a
//!   too-long pair fails before the first gradient. A resumed run scores it
//!   again, which gives the same constants.
//!
//! * **A pair with a prompt scores its answers; one without is scored
//!   whole.** A pair that states a `prompt` is rendered as that prompt's
//!   user turn answered by each side (prompt then side without a chat
//!   template), and only the answer's tokens are summed, as TRL scores its
//!   completions. A pair without one carries two complete texts: when the
//!   two share a leading prefix — which is exactly what `ster pairs
//!   synthesize` writes, `Question: …\nAnswer: …` — that prefix sits at the
//!   same positions in both sequences, so its log-probability is the same
//!   expression on both sides of the margin and cancels out of DPO's value
//!   *and* gradient. IPO averages instead of summing, which a shared prefix
//!   does not survive, so IPO is refused on a pair without a prompt.
//!
//! A run given a checkpoint directory writes its state every
//! `--checkpoint-every` steps and `--resume` continues it exactly, as
//! supervised fine-tuning does ([`super::super::checkpoint`]).

use wisent_errors::Fallible as Result;
use candle_core::Tensor;
use candle_nn::VarMap;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

use super::super::{
    batch,
    checkpoint::Position,
    encode::{encode_pairs, image_digests, pair_set_label},
    preflight::Trainable,
    run,
    validation::Tracker,
};
use crate::{artifact::PairSet, runtime::Runtime, workflow};

mod bipo;
mod options;
mod scoring;
mod strength;
mod training;

pub use bipo::{BipoOptions, BipoReport, bipo};
pub use options::DpoOptions;
pub use options::loss::{DpoLoss, LossSettings};
pub use options::report::DpoReport;
pub use strength::{Neutral, NeutralReport, StrengthCandidate, StrengthOptions, StrengthReport, strengths};
pub use training::dpo;

use options::SUBJECT;
use options::report::{Running, Totals};
use scoring::{Preference, Scored, Summary, reference_scores, step_loss};
use scoring::held::held_out;

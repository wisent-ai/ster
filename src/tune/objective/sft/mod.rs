//! sft — supervised fine-tuning: masked next-token cross-entropy.
//!
//! The plainest objective Ster has, and the only one that learns from a
//! completion someone already wrote. Everything about it that is a decision
//! rather than a default is one of two things:
//!
//! * **The prompt is never a target.** The loss window starts at the
//!   completion boundary ([`loss`]). An operator writing `{"prompt": …,
//!   "completion": …}` is not asking the model to learn to reproduce the
//!   prompt.
//! * **An over-long example is skipped, not truncated.** A cut completion is a
//!   different completion, and one that ends mid-sentence teaches the model to
//!   stop early.
//!
//! A run given a checkpoint directory writes its state there every
//! `--checkpoint-every` steps, and a run given `--resume` continues from the
//! newest one exactly where it stopped: the same shuffles are replayed, the
//! steps already taken are skipped, and the optimizer's moments and steps are
//! the ones the stopped run had.

mod loss;
mod options;
mod training;

use wisent_errors::Fallible as Result;
use candle_core::Tensor;
use candle_nn::VarMap;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

pub use options::{SftOptions, SftReport};
pub use training::sft;

use super::super::{
    artifact::{EvaluateOptions, evaluate},
    batch,
    checkpoint::Position,
    encode::{encode_examples, image_digests},
    examples::ExampleSet,
    preflight::Trainable,
    run,
    validation::Tracker,
};
use crate::{runtime::Runtime, workflow};
use options::{Running, SUBJECT};

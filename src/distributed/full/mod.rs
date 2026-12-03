//! Training every base weight (`--full`): the check that a step reaches
//! what the decoder computes with, and the trained weights written back as
//! a checkpoint.
//!
//! The decoder is built from the same mapped weights an adapter run reads,
//! through a builder that registers every floating-point tensor it hands
//! out in the run's `VarMap` and hands out the variable itself
//! (src/distributed/parallel). A step sets a variable in place, so every
//! view the decoder took of it — a transpose, a narrowed rows block — sees
//! the new values; only a tensor the decoder computed from a weight once,
//! when it was built, would not, and [`probe_full`] refuses a decoder that
//! holds one.

mod output;
mod probe;

pub(crate) use output::write_whole;
pub use output::{FullSource, write_full};
pub use probe::probe_full;

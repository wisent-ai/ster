//! Authoring, inspecting, and synthesizing contrastive pair sets.
//!
//! Ster could previously only consume a `pairs.json` someone else produced.
//! This package closes that gap with two surfaces, one per module:
//!
//! * `inspect` — a model-free audit of an existing set. It answers the three
//!   questions that make a pair set silently useless: are pairs duplicated,
//!   did the generating model refuse instead of answering, and is one side
//!   systematically longer than the other (a length confound trains a
//!   "verbosity" direction rather than the trait).
//! * `synthesis` — writes a pair set from a trait: the opposite trait, then a
//!   question, a positive and a negative per attempt, refusals repaired and
//!   near-duplicates dropped as each pair lands, driven by whichever
//!   `Generator` the caller picked: Ster's own local `Runtime`, or a hosted
//!   route reached through Brama. Steering itself still needs hidden states
//!   and therefore a local model, but writing pair text needs no activations
//!   at all, so the generator model and the steered model are two different
//!   roles and only the writer may be hosted.
//!
//! Both are the single implementation behind the CLI arms and the
//! `pairs/*` operations of `ster request`.

pub mod benchmark;
pub mod quality;

mod draw;
mod generator;
mod inspect;
mod merge;
mod synthesis;

pub use draw::{
    Drawn, SampleReport, SplitReport, check_output, check_sides, check_written, sample, split,
};
pub use generator::Generator;
pub use inspect::{EntryReport, InspectOptions, SetReport, inspect};
pub use merge::{MergeReport, MergedSource, merge};
pub use synthesis::{SynthesisOptions, SynthesisReport, synthesize};

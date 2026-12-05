//! How sweeping an artifact's strengths and layers fails
//! (src/workflow/sweep.rs): a sweep of no strength, and a layer to sweep
//! the artifact does not carry. The answers' monitor and the prompt set
//! fail as `ster.vector.score` and `ster.prompts` do.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;
use super::direction::DIRECTION;
use super::prompts::PROMPTS;

pub static STRENGTHS_NONE: Cause = Cause {
    id: "strengths-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "sweeping the strengths of {vector}",
    cause: "a sweep answers the prompts at each strength it is given, and it was given none",
    observed: "--strengths \"\"",
    remedy: "give the strengths to answer at, comma-separated, such as --strengths 0,2,4,8",
    test: "tests/steering/sweep.sh::a_sweep_of_no_strength_is_refused",
};

pub static LAYER_UNSWEPT: Cause = Cause {
    id: "layer-unswept",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "sweeping the layers of {vector}",
    cause: "--layers names layer {layer}, and the artifact carries layers {carried}, so it steers nothing there",
    observed: "--layers {layers}; the artifact carries {carried}",
    remedy: "give --layers some of {carried}, or leave it out to steer every layer the artifact carries at once",
    test: "tests/steering/sweep.sh::a_layer_the_artifact_lacks_is_refused",
};

/// `ster vector sweep`.
pub static SWEEP: Operation = Operation {
    id: "ster.vector.sweep",
    entries: &[concat!(crate::own_program!(), " vector sweep")],
    uses: &[&PROMPTS, &DIRECTION],
    summary: "answer a prompt set with an artifact at every strength, at every layer it carries or at each named layer alone, and score every answer along a probe artifact as the steered model read it and by its likelihood under the unsteered model",
    docs: DOCS,
    warnings: &[],
    causes: &[&STRENGTHS_NONE, &LAYER_UNSWEPT],
};

//! How combining steering artifacts into one fails
//! (src/workflow/combine.rs): a term that is not a path and a weight, no
//! term at all, artifacts of different models, and a combination that
//! leaves no direction at a layer.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;
use super::direction::DIRECTION;

pub static TERM_UNREADABLE: Cause = Cause {
    id: "term-unreadable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the term {given}",
    cause: "a term is an artifact's path and the weight it is added at, path:weight, and {given} {why}",
    observed: "--term {given}",
    remedy: "give each term as path:weight, such as --term calm.json:1 --term verbose.json:-0.5",
    test: "tests/steering/combine.sh::a_term_without_its_weight_is_refused",
};

pub static TERMS_NONE: Cause = Cause {
    id: "terms-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "combining steering artifacts",
    cause: "a combination is the weighted sum of its terms, and it was given none",
    observed: "--term given 0 times",
    remedy: "give at least one --term path:weight",
    test: "tests/steering/combine.sh::a_combination_of_no_term_is_refused",
};

pub static MODELS_DIFFER: Cause = Cause {
    id: "models-differ",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "combining steering artifacts",
    cause: "{path} is a direction of {model} ({hidden} wide), and {first} one of {first_model} ({first_hidden} wide), so their sum is a direction of neither",
    observed: "{path}: {model}, {hidden} wide; {first}: {first_model}, {first_hidden} wide",
    remedy: "combine artifacts trained for one model",
    test: "tests/steering/combine.sh::artifacts_of_two_models_are_refused",
};

pub static COMBINED_LENGTHLESS: Cause = Cause {
    id: "combined-lengthless",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "combining steering artifacts at layer {layer}",
    cause: "the weighted sum at layer {layer}, with the directions it is made orthogonal to written out, has no length, so it points nowhere",
    observed: "length {length} at layer {layer}",
    remedy: "change the weights, or project out fewer directions, so something of the sum is left at that layer",
    test: "tests/steering/combine.sh::a_sum_that_cancels_is_refused",
};

/// `ster vector combine`.
pub static COMBINE: Operation = Operation {
    id: "ster.vector.combine",
    entries: &[concat!(crate::own_program!(), " vector combine")],
    uses: &[&DIRECTION],
    summary: "write one steering artifact as the weighted sum of others' directions at every layer any of them carries, with named directions projected out, made unit-length, the length each layer's sum had kept",
    docs: DOCS,
    warnings: &[],
    causes: &[&TERM_UNREADABLE, &TERMS_NONE, &MODELS_DIFFER, &COMBINED_LENGTHLESS],
};

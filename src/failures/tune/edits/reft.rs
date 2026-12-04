//! How learning and applying a representation edit fails (`ster tune reft`,
//! src/tune/objective/reft.rs, src/artifact/intervention.rs): an edit of no
//! rank, an example set with images or with no example that fits, and an
//! intervention file that is not one or was learned on another model.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;
use super::examples::EXAMPLES;

pub static RANK_NONE: Cause = Cause {
    id: "reft-rank-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "learning a representation edit",
    cause: "the edit is rank {rank}, and an edit of rank 0 moves no state",
    observed: "--rank {rank}",
    remedy: "give --rank at least 1, such as --rank 4",
    test: "tests/tuning/verbs/reft.sh::an_edit_of_no_rank_is_refused",
};

pub static IMAGES_UNREAD: Cause = Cause {
    id: "reft-images-unread",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "learning a representation edit from {path}",
    cause: "example {index} shows {count} images, and a representation edit is learned on text examples alone",
    observed: "example {index}: {count} images",
    remedy: "learn the edit on examples without images, or train adapters with ster tune sft on these",
    test: "tests/tuning/verbs/reft.sh::an_example_with_images_is_refused",
};

pub static NOTHING_FITS: Cause = Cause {
    id: "reft-nothing-fits",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "learning a representation edit from {path}",
    cause: "every one of its {count} examples is longer than --max-sequence {max} tokens, so no step has an example to learn from",
    observed: "{count} examples, the shortest {shortest} tokens; --max-sequence {max}",
    remedy: "raise --max-sequence to at least {shortest}, or give shorter examples",
    test: "tests/tuning/verbs/reft.sh::examples_that_all_run_long_are_refused",
};

pub static INTERVENTION_MALFORMED: Cause = Cause {
    id: "intervention-malformed",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the intervention {path}",
    cause: "{what}",
    observed: "{path}: rank {rank}, hidden size {hidden}",
    remedy: "give an intervention written by ster tune reft, unedited",
    test: "tests/tuning/verbs/reft.sh::an_intervention_that_is_not_one_is_refused",
};

pub static INTERVENTION_FOREIGN: Cause = Cause {
    id: "intervention-foreign",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "applying the intervention {path} to {model}",
    cause: "it was learned on {trained} ({hidden} wide, layer {layer}), and {model} is {width} wide with {layers} layers, so it edits states it never read",
    observed: "intervention: {trained}, {hidden} wide, layer {layer}; model: {model}, {width} wide, {layers} layers",
    remedy: "apply an intervention learned on {model}, or learn one with ster tune reft --model {model}",
    test: "tests/tuning/verbs/reft.sh::an_intervention_of_another_model_is_refused",
};

/// `ster tune reft`, and the intervention it writes, which `ster generate
/// --intervention` applies.
pub static REFT: Operation = Operation {
    id: "ster.tune.reft",
    entries: &[
        concat!(crate::own_program!(), " tune reft"),
        concat!(crate::own_program!(), " request tune/reft"),
    ],
    uses: &[&EXAMPLES],
    summary: "learn a low-rank edit of one layer's states (DiReFT) that makes the frozen model write the examples' completions, and apply it at generation",
    docs: DOCS,
    warnings: &[],
    causes: &[&RANK_NONE, &IMAGES_UNREAD, &NOTHING_FITS, &INTERVENTION_MALFORMED, &INTERVENTION_FOREIGN],
};

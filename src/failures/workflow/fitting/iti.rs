//! How fitting an inference-time intervention fails (src/workflow/iti.rs):
//! the number of heads asked for, and a layer whose mixer has no attention
//! heads to probe.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;
use super::direction::DIRECTION;
use super::holdout::HOLDOUT;

pub static HEADS_NONE: Cause = Cause {
    id: "heads-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "choosing the attention heads an intervention moves",
    cause: "--heads 0 keeps no head, so the intervention would move nothing",
    observed: "--heads 0",
    remedy: "give --heads at least 1, such as 8",
    test: "tests/steering/iti.sh::no_head_is_refused",
};

pub static HEADS_TOO_MANY: Cause = Cause {
    id: "heads-too-many",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "choosing the attention heads an intervention moves",
    cause: "--heads {heads} asks for more heads than the {available} the selected layers hold",
    observed: "--heads {heads}; layers {layers} hold {available} heads",
    remedy: "give --heads at most {available}, or select more layers",
    test: "tests/steering/iti.sh::more_heads_than_the_layers_hold_are_refused",
};

pub static HEADS_ABSENT: Cause = Cause {
    id: "heads-absent",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the attention heads of layer {layer} of {model}",
    cause: "layer {layer} mixes its positions without attention heads (a state-space, convolution or recurrent mixer), so it has no head output to probe",
    observed: "layer {layer}: no attention output was read",
    remedy: "select only layers that attend with --layers",
    test: "tests/steering/iti.sh::a_layer_without_attention_heads_is_refused",
};

/// `ster vector iti`: probing every attention head on the pairs and writing
/// the best heads' shifts as a steering artifact.
pub static ITI: Operation = Operation {
    id: "ster.vector.iti",
    entries: &[concat!(crate::own_program!(), " vector iti"), concat!(crate::own_program!(), " request vector/iti")],
    uses: &[&HOLDOUT, &DIRECTION],
    summary: "read every attention head's output on both sides of every pair, rank the heads by a logistic probe's accuracy on held-out pairs, and write the chosen heads' mass-mean shifts, mapped into the residual stream through each layer's output projection, as a steering artifact",
    docs: DOCS,
    warnings: &[],
    causes: &[&HEADS_NONE, &HEADS_TOO_MANY, &HEADS_ABSENT],
};

//! How steering a loaded model with an artifact fails
//! (src/runtime/infer/steering/steer.rs), and the layer every artifact and every
//! single-layer read names (src/runtime/mod.rs).

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;

pub static LAYER_OUTSIDE: Cause = Cause {
    id: "layer-outside",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading layer {layer} of the model",
    cause: "layer {layer} is outside the model's {count} layers",
    observed: "layers named: {layers}; the model has layers 0 to {last}",
    remedy: "name a layer from 0 to {last}, or use the artifact with the model it was trained on",
    test: "tests/runtime/steer.sh::a_vector_past_the_model_layers_is_refused",
};

/// A layer every artifact and every single-layer read is checked against.
pub static LAYERS: Operation = Operation {
    id: "ster.runtime.layers",
    entries: &[],
    uses: &[],
    summary: "check that every layer an artifact or a read names is one of the model's",
    docs: DOCS,
    warnings: &[],
    causes: &[&LAYER_OUTSIDE],
};

pub static MODEL_OTHER: Cause = Cause {
    id: "model-other",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "steering {model} with the {trait_name} artifact",
    cause: "the artifact was trained for model {trained}, current model is {model}",
    observed: "trained for: {trained}",
    remedy: concat!("steer the model the artifact was trained for, --model {trained}, or train a vector for this one with ", crate::own_program!(), " vector train"),
    test: "tests/runtime/steer.sh::a_vector_for_another_model_is_refused",
};

pub static WIDTH_OTHER: Cause = Cause {
    id: "width-other",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "steering {model} with the {trait_name} artifact",
    cause: "artifact width {trained} does not match model width {width}",
    observed: "artifact hidden_size: {trained}; model hidden_size: {width}",
    remedy: "steer the model the artifact was trained for; a vector fits only the width it was trained at",
    test: "tests/runtime/steer.sh::a_vector_of_another_width_is_refused",
};

pub static STRENGTH_NOT_FINITE: Cause = Cause {
    id: "strength-not-finite",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "scaling the steering vectors",
    cause: "steering strength {strength} is not finite",
    observed: "--strength {strengths}",
    remedy: "give every --strength a finite number, such as 4",
    test: "tests/runtime/steer.sh::a_strength_that_is_not_finite_is_refused",
};

pub static STRENGTHS_ZERO: Cause = Cause {
    id: "strengths-zero",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "scaling the steering vectors",
    cause: "every steering strength is zero, so the vectors would steer nothing",
    observed: "--strength {strengths}",
    remedy: "give at least one --strength other than zero, or leave --vector out to generate unsteered",
    test: "tests/runtime/steer.sh::strengths_of_zero_are_refused",
};

pub static STRENGTH_UNREADABLE: Cause = Cause {
    id: "strength-unreadable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the steering strength {given}",
    cause: "{given} is neither a number nor a list of layer:strength pairs",
    observed: "the part that is not either: {part}",
    remedy: "give one number, such as 4, or layer:strength pairs separated by commas, such as 8:4,9:2",
    test: "tests/runtime/steer.sh::a_strength_that_is_no_number_is_refused",
};

pub static STRENGTH_LAYER_ABSENT: Cause = Cause {
    id: "strength-layer-absent",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "scaling the {trait_name} artifact layer by layer",
    cause: "--strength names layer {layer}, which the {trait_name} artifact carries no vector at",
    observed: "the artifact carries layers {layers}",
    remedy: "name only layers the artifact carries, or give one number to scale every layer it carries",
    test: "tests/runtime/steer.sh::a_strength_for_a_layer_the_artifact_lacks_is_refused",
};

pub static ABLATE_LAYERS_MANY: Cause = Cause {
    id: "ablate-layers-many",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "writing the {trait_name} direction out of every layer",
    cause: "--ablate-everywhere takes an artifact of one layer, and the {trait_name} artifact carries {count}",
    observed: "the artifact carries layers {layers}",
    remedy: "train the direction at one layer (--layers N), or name the artifact with --ablate to write each layer's own direction out at that layer",
    test: "tests/runtime/steer.sh::ablating_everywhere_with_several_layers_is_refused",
};

pub static CONDITION_LAYER_ABSENT: Cause = Cause {
    id: "condition-layer-absent",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the condition {trait_name} at layer {layer}",
    cause: "the {trait_name} artifact carries no vector at layer {layer}",
    observed: "the artifact carries layers {layers}",
    remedy: "name one of the layers the condition artifact carries with --condition-layer",
    test: "tests/runtime/steer.sh::a_condition_at_a_layer_the_artifact_lacks_is_refused",
};

pub static CONDITION_THRESHOLD: Cause = Cause {
    id: "condition-threshold",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the condition {trait_name} at layer {layer}",
    cause: "the condition threshold {threshold} is not a cosine similarity from -1 to 1",
    observed: "--condition-threshold {threshold}",
    remedy: "give a finite --condition-threshold from -1 to 1, such as 0.1",
    test: "tests/runtime/steer.sh::a_condition_threshold_past_one_is_refused",
};

pub static SCOPE_UNKNOWN: Cause = Cause {
    id: "scope-unknown",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading which passes steering applies to",
    cause: "{given} is not a set of positions steering applies to",
    observed: "--steer-positions {given}; expected one of {expected}",
    remedy: "give --steer-positions all, prompt or generated",
    test: "tests/runtime/steer.sh::an_unknown_steering_scope_is_refused",
};

/// Adding steering artifacts to a loaded model's residual stream.
pub static STEER: Operation = Operation {
    id: "ster.runtime.steer",
    entries: &[],
    uses: &[&LAYERS],
    summary: "check that each steering artifact was trained for this model at its width and layers, scale every vector by its strength (per layer when asked), write ablated directions out, keep to the passes asked for, and read a condition that gates steering",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &MODEL_OTHER,
        &WIDTH_OTHER,
        &STRENGTH_NOT_FINITE,
        &STRENGTHS_ZERO,
        &STRENGTH_UNREADABLE,
        &STRENGTH_LAYER_ABSENT,
        &ABLATE_LAYERS_MANY,
        &CONDITION_LAYER_ABSENT,
        &CONDITION_THRESHOLD,
        &SCOPE_UNKNOWN,
    ],
};

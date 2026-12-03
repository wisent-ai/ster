//! How reading a sparse autoencoder and using its features fails
//! (src/sae): its files, its weights' shapes, the model it is read with,
//! and the feature named.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;
use super::direction::DIRECTION;

pub static SAE_UNREADABLE: Cause = Cause {
    id: "sae-unreadable",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the sparse autoencoder at {path}",
    cause: "{path} holds neither SAELens' cfg.json and sae_weights.safetensors nor Gemma Scope's params.npz: {error}",
    observed: "{path}: {error}",
    remedy: "name a directory (or --sae-path inside a Hugging Face repository) that holds cfg.json and sae_weights.safetensors, or params.npz",
    test: "tests/steering/sae.sh::a_directory_without_an_autoencoder_is_refused",
};

pub static SAE_SHAPE: Cause = Cause {
    id: "sae-shape",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the sparse autoencoder at {path}",
    cause: "its {tensor} is {found}, where an autoencoder of {features} features over a {width}-wide stream holds {expected}",
    observed: "{tensor}: {found}",
    remedy: "name an autoencoder whose W_enc, W_dec, b_enc and b_dec agree on its width and feature count",
    test: "tests/steering/sae.sh::weights_of_disagreeing_shapes_are_refused",
};

pub static SAE_WIDTH: Cause = Cause {
    id: "sae-width",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading {model}'s layer {layer} through the sparse autoencoder at {path}",
    cause: "the autoencoder reads a {width}-wide stream and the model's is {hidden} wide",
    observed: "autoencoder d_in: {width}; model hidden_size: {hidden}",
    remedy: "use the autoencoder trained on this model's residual stream",
    test: "tests/steering/sae.sh::an_autoencoder_of_another_width_is_refused",
};

pub static FEATURE_PAST: Cause = Cause {
    id: "feature-past",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "taking feature {feature} of the sparse autoencoder at {path}",
    cause: "the autoencoder has features 0 to {last}, and {feature} is past them",
    observed: "--feature {feature}; d_sae {features}",
    remedy: "name a feature from 0 to {last}",
    test: "tests/steering/sae.sh::a_feature_past_the_autoencoder_is_refused",
};

pub static TOP_NONE: Cause = Cause {
    id: "top-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "ranking the sparse autoencoder's features",
    cause: "--top 0 ranks no feature",
    observed: "--top 0",
    remedy: "give --top at least 1, such as 10",
    test: "tests/steering/sae.sh::ranking_no_feature_is_refused",
};

/// `ster vector sae feature` and `ster vector sae rank`: a sparse
/// autoencoder's features as steering directions.
pub static SAE: Operation = Operation {
    id: "ster.vector.sae",
    entries: &[
        concat!(crate::own_program!(), " vector sae feature"),
        concat!(crate::own_program!(), " vector sae rank"),
        concat!(crate::own_program!(), " request vector/sae-feature"),
        concat!(crate::own_program!(), " request vector/sae-rank"),
    ],
    uses: &[&DIRECTION],
    summary: "read a sparse autoencoder in SAELens' or Gemma Scope's layout, write one feature's decoder direction as a steering artifact, and rank its features by how much more the pairs' positive sides activate them",
    docs: DOCS,
    warnings: &[],
    causes: &[&SAE_UNREADABLE, &SAE_SHAPE, &SAE_WIDTH, &FEATURE_PAST, &TOP_NONE],
};

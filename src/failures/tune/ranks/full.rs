//! How a full-parameter run fails (`--full`, src/distributed/full): a policy
//! run without the frozen reference its KL term reads, a decoder whose
//! weights a step could not reach, and writing the trained weights back as
//! a checkpoint of the source's own shape.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;

pub static FULL_PRECISION: Cause = Cause {
    id: "full-precision",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting a full-parameter run of {subject}",
    cause: "--full trains the base weights themselves, and a weight held at {precision} rounds away an update below its own ulp, so every base weight is held and stepped in f32",
    observed: "--full --precision {precision}",
    remedy: "leave --precision at f32 with --full, or train adapters (drop --full) at {precision}",
    test: "tests/tuning/ranks/full.sh::a_full_run_in_half_precision_is_refused",
};

pub static FULL_REFERENCE: Cause = Cause {
    id: "full-reference",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting a full-parameter run of group-relative policy optimization",
    cause: "the KL term is measured against a frozen reference, and --full trains the base weights the reference otherwise is, so without a reference of its own the reference would move with the policy and the term would be zero",
    observed: "--full --beta {beta} without --reference",
    remedy: concat!("give --reference local (a frozen copy of the base, split and sharded as the policy is) or --reference URL (a `", crate::own_program!(), " serve` of the base model), or give --beta 0"),
    test: "tests/tuning/ranks/full.sh::a_full_policy_run_with_a_kl_term_is_refused",
};

pub static FULL_STALE: Cause = Cause {
    id: "full-stale",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "opening every base weight of {model} to train",
    cause: "the decoder holds {count} tensors it computed from the stored weights when it was built, so a step would change the stored weights and leave these as they were",
    observed: "{count} derived tensors, shaped {shapes}",
    remedy: "train adapters on this model (drop --full); full-parameter training reads only decoders that hold their stored weights as they are",
    test: "tests/tuning/ranks/full.sh::a_decoder_that_copies_its_weights_is_refused",
};

pub static FULL_GGUF: Cause = Cause {
    id: "full-gguf",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "starting a full-parameter run of {model}",
    cause: "{model} is one GGUF file of quantized tensors, and a full-parameter run writes every trained weight back in the layout and dtype its source stored it in",
    observed: "{model}: GGUF weights {files}",
    remedy: "train the safetensors release of {model} with --full, or train adapters (drop --full) on this file",
    test: "tests/tuning/ranks/full.sh::a_full_run_of_a_gguf_model_is_refused",
};

pub static FULL_UNSTORED: Cause = Cause {
    id: "full-unstored",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "writing the trained weights of {model} to {output}",
    cause: "the decoder trained {name}, which {model}'s weight files store under no name of that form: its release names its tensors its own way",
    observed: "trained {name}; the weight files hold {stored} tensors",
    remedy: "train adapters (drop --full) on this model, whose names the adapter placement maps",
    test: "tests/tuning/ranks/full.sh::a_trained_weight_the_source_does_not_store_is_refused",
};

/// Opening every base weight to train and writing them back.
pub static FULL: Operation = Operation {
    id: "ster.tune.full",
    entries: &[],
    uses: &[],
    summary: "map every base weight of a model as a trained f32 tensor, check that a step reaches what the decoder computes with, and write the trained weights back as a checkpoint beside the source's config and tokenizer",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &FULL_PRECISION,
        &FULL_REFERENCE,
        &FULL_STALE,
        &FULL_GGUF,
        &FULL_UNSTORED,
    ],
};

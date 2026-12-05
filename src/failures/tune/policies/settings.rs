//! How the numbers every trainer takes fail: the passes, accumulation,
//! batch, learning rate and sequence limit (src/tune/preflight.rs), refused
//! before any model, data set or checkpoint is read.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;

pub static PASSES_NONE: Cause = Cause {
    id: "passes-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting {subject}",
    cause: "{subject} requires at least one {pass}",
    observed: "--{pass}s 0",
    remedy: "give --{pass}s a count of at least 1",
    test: "tests/tuning/scales/settings.sh::no_pass_is_refused_before_the_model_loads",
};

pub static ACCUMULATION_NONE: Cause = Cause {
    id: "accumulation-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting {subject}",
    cause: "{subject} requires an accumulation of at least one {unit}",
    observed: "--accumulation {value}",
    remedy: "give --accumulation a count of at least 1; 1 steps the optimizer after every forward pass",
    test: "tests/tuning/scales/settings.sh::no_accumulation_is_refused_before_the_model_loads",
};

pub static BATCH_NONE: Cause = Cause {
    id: "batch-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting {subject}",
    cause: "{subject} requires a batch of at least one {unit}",
    observed: "--batch-size {value}",
    remedy: "give --batch-size a count of at least 1; 1 reproduces an unbatched run byte for byte",
    test: "tests/tuning/scales/settings.sh::no_batch_is_refused_before_the_model_loads",
};

pub static LEARNING_RATE_UNUSABLE: Cause = Cause {
    id: "learning-rate-unusable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting {subject}",
    cause: "{subject} requires a finite learning rate above zero",
    observed: "--learning-rate {value}",
    remedy: "give --learning-rate a finite number above zero, such as 0.0001",
    test: "tests/tuning/scales/settings.sh::an_unusable_learning_rate_is_refused_before_the_model_loads",
};

pub static SEQUENCE_SHORT: Cause = Cause {
    id: "sequence-short",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting {subject}",
    cause: "max_sequence must be at least two tokens, so that one token can predict another",
    observed: "--max-sequence {value}",
    remedy: "give --max-sequence at least 2, as many tokens as the longest {unit} the run should train on",
    test: "tests/tuning/scales/settings.sh::a_sequence_limit_below_two_is_refused_before_the_model_loads",
};

pub static GRAD_NORM_UNUSABLE: Cause = Cause {
    id: "grad-norm-unusable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting {subject}",
    cause: "{subject} clips each step's whole gradient to --max-grad-norm, which must be a finite number above zero: at zero or below every step would be erased, and a norm that is not a number clips nothing",
    observed: "--max-grad-norm {value}",
    remedy: "give --max-grad-norm a finite number above zero, the largest L2 norm one step's whole gradient may keep, or leave it out to step every gradient unclipped",
    test: "tests/tuning/scales/settings.sh::an_unusable_gradient_norm_is_refused_before_the_model_loads",
};

pub static OPTIMIZER_SETTING: Cause = Cause {
    id: "optimizer-setting",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting the optimizer of {subject}",
    cause: "--{flag} {value} is not {bound}, and AdamW takes no other",
    observed: "--{flag} {value}",
    remedy: "give --{flag} {example}",
    test: "tests/tuning/scales/settings.sh::an_optimizer_setting_out_of_range_is_refused",
};

pub static VALIDATION_UNPAIRED: Cause = Cause {
    id: "validation-unpaired",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "scoring a held-out set during the run",
    cause: concat!("the held-out set {set} names is scored every --eval-every steps, so {given} needs {missing}; ", crate::own_name!(), " assumes neither"),
    observed: "{given} given without {missing}",
    remedy: "give both {set} and --eval-every, or neither and no --keep best",
    test: "tests/tuning/scales/settings.sh::validation_without_its_pair_is_refused",
};

pub static KEEP_UNKNOWN: Cause = Cause {
    id: "keep-unknown",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading which weights the run writes",
    cause: "--keep {value} is neither last, the weights of the last step, nor best, those of the lowest held-out loss",
    observed: "--keep {value}",
    remedy: "give --keep last or --keep best",
    test: "tests/tuning/scales/settings.sh::an_unknown_keep_is_refused",
};

pub static PACK_NARROW: Cause = Cause {
    id: "pack-narrow",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "packing the examples into rows of {pack} tokens",
    cause: "an example may be as long as --max-sequence {max} tokens, and a row of {pack} could not hold it",
    observed: "--pack {pack}; --max-sequence {max}",
    remedy: "give --pack at least {max}, or leave it out to read one example a row",
    test: "tests/tuning/scales/packing.sh::a_pack_narrower_than_an_example_is_refused",
};

pub static PACK_UNFIT: Cause = Cause {
    id: "pack-unfit",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "packing the examples of a run on {model}",
    cause: "{why}, so an example packed beside others would not read what it reads alone",
    observed: "--pack {pack} on {model}",
    remedy: "leave --pack out on this model, so each example reads one row of its own",
    test: "tests/tuning/scales/packing.sh::a_model_that_cannot_pack_is_refused",
};

pub static PACK_IMAGES: Cause = Cause {
    id: "pack-images",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "packing the examples of the set {set}",
    cause: "example {index} shows images, whose features fill the image tokens of a row of its own",
    observed: "--pack {pack}; example {index}: {count} images",
    remedy: "leave --pack out for examples with images",
    test: "tests/tuning/scales/packing.sh::examples_with_images_are_not_packed",
};

/// The numbers every trainer refuses before it reads anything.
pub static SETTINGS: Operation = Operation {
    id: "ster.tune.settings",
    entries: &[],
    uses: &[],
    summary: "check the passes, accumulation, batch, learning rate, sequence limit, gradient norm, AdamW settings and held-out scoring a training run is given, before any model, data or checkpoint is read",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &PASSES_NONE,
        &ACCUMULATION_NONE,
        &BATCH_NONE,
        &LEARNING_RATE_UNUSABLE,
        &SEQUENCE_SHORT,
        &GRAD_NORM_UNUSABLE,
        &OPTIMIZER_SETTING,
        &VALIDATION_UNPAIRED,
        &KEEP_UNKNOWN,
        &PACK_NARROW,
        &PACK_UNFIT,
        &PACK_IMAGES,
    ],
};

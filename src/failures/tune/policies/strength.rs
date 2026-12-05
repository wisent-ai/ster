//! How choosing the strength a steering artifact is added at fails
//! (src/tune/objective/dpo/strength.rs): the strengths to measure and the
//! settings they are measured with, checked before any pair is scored.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;
use super::run::RUN;

pub static STRENGTHS_NONE: Cause = Cause {
    id: "strengths-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "choosing the strength to add the steering artifact at",
    cause: "strength selection needs at least one strength to measure",
    observed: "strengths: []; --batch-size {batch}; --max-sequence {max_sequence}",
    remedy: "name the strengths to measure, comma-separated, such as --strengths 0.5,1,2",
    test: "tests/tuning/scales/strength.sh::no_strength_is_refused",
};

pub static STRENGTH_NOT_FINITE: Cause = Cause {
    id: "strength-not-finite",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "choosing the strength to add the steering artifact at",
    cause: "strength selection needs finite strengths, not {strength}",
    observed: "--strengths {strengths}",
    remedy: "give --strengths finite numbers only, such as 0.5,1,2",
    test: "tests/tuning/scales/strength.sh::a_strength_that_is_not_finite_is_refused",
};

pub static SETTING_MISSING: Cause = Cause {
    id: "setting-missing",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "choosing the strength to add the steering artifact at",
    cause: concat!("--strengths needs --{flag}; ", crate::own_name!(), " assumes none"),
    observed: "--strengths given without --{flag}",
    remedy: "give --{flag} beside --strengths",
    test: "tests/tuning/scales/strength.sh::strengths_without_a_batch_are_refused",
};

pub static SETTING_ZERO: Cause = Cause {
    id: "setting-zero",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "choosing the strength to add the steering artifact at",
    cause: "strength selection requires {name} of at least one",
    observed: "--{flag} 0",
    remedy: "give --{flag} at least 1",
    test: "tests/tuning/scales/strength.sh::a_batch_of_zero_is_refused",
};

pub static NEUTRAL_UNPAIRED: Cause = Cause {
    id: "neutral-unpaired",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "measuring what each strength does to neutral text",
    cause: concat!("--neutral and --neutral-tokens go together: the prompts continued and how many tokens each continuation holds; ", crate::own_name!(), " assumes neither"),
    observed: "{given} given without {missing}",
    remedy: "give both --neutral and --neutral-tokens, or neither",
    test: "tests/steering/side-effects.sh::neutral_prompts_without_a_length_are_refused",
};

pub static NEUTRAL_NOTHING: Cause = Cause {
    id: "neutral-nothing",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "measuring what each strength does to neutral text",
    cause: "the model ended every neutral prompt's continuation before its first token, so there is no continuation to measure a strength on",
    observed: "{prompts} neutral prompts, each continued by 0 tokens",
    remedy: "give neutral prompts the model continues, such as the beginnings of ordinary sentences",
    test: "tests/steering/side-effects.sh::neutral_prompts_the_model_does_not_continue_are_refused",
};

/// Measuring a steering artifact at each named strength and choosing one,
/// and, with neutral prompts, what each strength does to text the pairs do
/// not hold.
pub static STRENGTH: Operation = Operation {
    id: "ster.tune.strength",
    entries: &[concat!(crate::own_program!(), " vector evaluate --strengths"), concat!(crate::own_program!(), " request vector/evaluate")],
    uses: &[&RUN],
    summary: "measure how far each named strength moves the model's log-probability of every pair's positive side over its negative side, and choose the one that orders the most pairs; with neutral prompts, measure each strength's divergence from the unsteered model on their unsteered continuations",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &STRENGTHS_NONE,
        &STRENGTH_NOT_FINITE,
        &SETTING_MISSING,
        &SETTING_ZERO,
        &NEUTRAL_UNPAIRED,
        &NEUTRAL_NOTHING,
    ],
};

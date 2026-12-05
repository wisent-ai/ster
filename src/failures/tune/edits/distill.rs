//! How distilling a steered model into adapters fails
//! (src/cli/tune/train/distill.rs): a teacher that is not steered, an
//! example the teacher cannot be asked, an answer it never gave, and a
//! distilled set that would overwrite its source.

use wisent_errors::{Cause, Code, Operation};

use super::super::lora::{SPEC, artifact::ARTIFACT};
use super::super::model::weights::LOAD;
use super::super::runtime::steer::STEER;
use super::DOCS;
use super::checkpoint::SAVE;
use super::distributed::RANKS;
use super::examples::EXAMPLES;
use super::full::FULL;
use super::resume::RESUME;
use super::run::RUN;
use super::settings::SETTINGS;

/// What every cause of distillation says failed.
const FAILED: &str = "distilling a steered model into adapters";

pub static TEACHER_UNSTEERED: Cause = Cause {
    id: "teacher-unsteered",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: FAILED,
    cause: "distillation needs a teacher that differs from the student, and without a --vector the teacher is the base model itself, whose answers the adapters would learn to give unchanged",
    observed: "--vector given 0 times",
    remedy: "give the steering the adapters learn to reproduce, as --vector with its --strength, such as --vector honesty.json --strength 4",
    test: "tests/tuning/verbs/distill.sh::distilling_without_a_vector_is_refused",
};

pub static DISTILLED_OVER_SOURCE: Cause = Cause {
    id: "distilled-over-source",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: FAILED,
    cause: "the distilled examples would be written over the examples they are distilled from, which would lose the source's own completions",
    observed: "--examples {path} and --distilled {path}",
    remedy: "give --distilled a path of its own, such as distilled.json beside the examples",
    test: "tests/tuning/verbs/distill.sh::writing_the_distilled_examples_over_their_source_is_refused",
};

pub static EXAMPLE_UNSUPPORTED: Cause = Cause {
    id: "example-unsupported",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: FAILED,
    cause: "the steered teacher answers each example's prompt, under its system turn when it has one, and example {index} is {form}, which the teacher cannot be asked",
    observed: "example {index} of {examples}: {form}",
    remedy: concat!("distill from examples of a prompt and a completion without images, or train these examples with ", crate::own_program!(), " tune sft"),
    test: "tests/tuning/verbs/distill.sh::an_example_of_a_conversation_is_refused",
};

pub static ANSWER_EMPTY: Cause = Cause {
    id: "answer-empty",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: FAILED,
    cause: "the steered teacher ended its answer to example {index} before its first token, so there is no answer to train the adapters toward",
    observed: "{empty} of {examples} answers empty, the first to example {index}",
    remedy: "lower the --strength the teacher is steered at, which pushes it to end its answers at once, or leave out the prompts it does not answer",
    test: "tests/tuning/verbs/distill.sh::an_answer_the_teacher_never_gives_is_refused",
};

/// `ster tune distill`: steered answers to the examples' prompts, then
/// supervised fine-tuning on them.
pub static DISTILL: Operation = Operation {
    id: "ster.tune.distill",
    entries: &[concat!(crate::own_program!(), " tune distill"), concat!(crate::own_program!(), " request tune/distill")],
    uses: &[
        &SPEC, &SETTINGS, &EXAMPLES, &LOAD, &STEER, &RUN, &RESUME, &SAVE, &RANKS, &FULL, &ARTIFACT,
    ],
    summary: "answer each example's prompt with the model steered by the named vectors, write those answers as a set of examples, and train LoRA adapters on it so the unsteered model with them answers as the steered one did",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &TEACHER_UNSTEERED,
        &DISTILLED_OVER_SOURCE,
        &EXAMPLE_UNSUPPORTED,
        &ANSWER_EMPTY,
    ],
};

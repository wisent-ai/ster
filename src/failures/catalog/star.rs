//! How the GitHub star request fails (src/cli/admin/star.rs): the `star-request`
//! journey the shared onboarding runtime (`wisent-onboarding-client`) runs
//! and keeps in `$XDG_STATE_HOME/ster/onboarding.json`, read by `ster star`
//! and `ster request star/*`, and counted after a run of a model completes.
//! The runtime answers one of four kinds of `JourneyError`; the kind decides
//! the cause and its sentence is quoted. `Storage` carries the runtime's
//! typed `StorageError` (wisent-onboarding-client 0.2.0), whose own sentence
//! names the one reason among many (no state directory, no USER, a file it
//! cannot read, write, lock or set aside, a state that is no journey, a
//! poisoned lock) and the fix for it, so the cause defers to that sentence
//! instead of giving one directory-permission remedy to all of them.

use wisent_errors::{Cause, Code, Operation};

/// docs/guide/errors/onboarding.md, where this functionality is listed.
const DOCS: &str = page!("onboarding");

const STEP: &str = "{step} the GitHub star request kept in {file}";

pub static STORAGE: Cause = Cause {
    id: "journey-storage",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: STEP,
    cause: "the onboarding runtime could not keep the request's journey state, for the reason its answer below names",
    observed: "{file} ({state}); its directory {directory} ({directory_state}); XDG_STATE_HOME {xdg}; HOME {home}; USER {user}; the runtime answered: {said}",
    remedy: concat!("do what the runtime's answer names for its reason; a file that holds no journey state is set aside by `", crate::own_program!(), " star reset`"),
    test: "tests/onboarding/star.sh::a_state_directory_that_cannot_be_made_is_refused",
};

pub static INVALID: Cause = Cause {
    id: "journey-invalid",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: STEP,
    cause: "the onboarding runtime refused the star-request journey: the journey it carries or the progress stored for it holds a screen, stage, repository or count the runtime does not read",
    observed: "{file} ({state}); repository {repository}; the runtime answered: {said}",
    remedy: concat!("`", crate::own_program!(), " star reset` counts from zero with the journey this ", crate::own_program!(), " carries; if it refuses too, install a ", crate::own_program!(), " release built with a current wisent-onboarding-client"),
    test: "tests/onboarding/star.sh::a_journey_the_runtime_refuses_is_refused",
};

pub static TRANSPORT: Cause = Cause {
    id: "journey-transport",
    code: Code::InfraDown,
    usage: false,
    exit: None,
    failed: STEP,
    cause: "the onboarding runtime's transport did not answer, which the offline transport the star request uses never does",
    observed: "{file} ({state}); the runtime answered: {said}",
    remedy: concat!("run the command again; if it refuses again, install a ", crate::own_program!(), " release built with a current wisent-onboarding-client"),
    test: "tests/onboarding/star.sh::a_transport_that_does_not_answer_is_refused",
};

pub static NOT_STARTED: Cause = Cause {
    id: "journey-not-started",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: STEP,
    cause: "the onboarding runtime holds no progress of the star-request journey right after opening it, so there is no stage to read",
    observed: "{file} ({state}); the runtime answered: {said}",
    remedy: concat!("`", crate::own_program!(), " star reset` starts the journey again from zero"),
    test: "tests/onboarding/star.sh::a_journey_without_progress_is_refused",
};

/// Reading, dismissing, resetting and counting the GitHub star request.
pub static STAR: Operation = Operation {
    id: "ster.star",
    entries: &[
        concat!(crate::own_program!(), " star status"),
        concat!(crate::own_program!(), " star dismiss"),
        concat!(crate::own_program!(), " star reset"),
        concat!(crate::own_program!(), " request star/status"),
        concat!(crate::own_program!(), " request star/dismiss"),
        concat!(crate::own_program!(), " request star/reset"),
    ],
    uses: &[],
    summary: "read, dismiss or reset the GitHub star request the shared onboarding runtime keeps per user, and count each completed run of a model toward it",
    docs: DOCS,
    warnings: &[],
    causes: &[&STORAGE, &INVALID, &TRANSPORT, &NOT_STARTED],
};

pub(super) static OPERATIONS: &[&Operation] = &[&STAR];

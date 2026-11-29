//! How the servers a policy run reads fail (src/tune/objective/grpo/rollout): the
//! rollout server that samples with the current weights and takes every
//! step's, and the reference server that scores with the frozen base.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;

const SERVE: &str = concat!("start `", crate::own_program!(), " serve` of the same model at {url}");

pub static REMOTE_UNREACHABLE: Cause = Cause {
    id: "remote-unreachable",
    code: Code::InfraDown,
    usage: false,
    exit: None,
    failed: "{what} at {url}",
    cause: "no answer came from the server",
    observed: "transport error ({kind}): {error}",
    remedy: SERVE,
    test: "tests/tuning/ranks/remote.rs::tuning_ranks_remote_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static REMOTE_REFUSED: Cause = Cause {
    id: "remote-refused",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "{what} at {url}",
    cause: "the server answered HTTP {status}",
    observed: "HTTP {status}: {body}",
    remedy: concat!("give the address of a `", crate::own_program!(), " serve` that offers {path}; a 401 or 403 means its --weights-token-env token is not the one this run sends"),
    test: "tests/tuning/ranks/remote.rs::tuning_ranks_remote_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static REMOTE_ANSWER: Cause = Cause {
    id: "remote-answer",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "reading the answer to {what} from {url}",
    cause: "the answer is not {shape}",
    observed: "{error}; answer: {body}",
    remedy: concat!("give the address of a `", crate::own_program!(), " serve` of this version, whose answers carry {shape}"),
    test: "tests/tuning/ranks/remote.rs::tuning_ranks_remote_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static WEIGHTS_TOKEN_ABSENT: Cause = Cause {
    id: "weights-token-absent",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the token the rollout server takes weights with",
    cause: "the environment variable {name} that --weights-token-env names is {state}, and the rollout server takes a step's weights only with its token",
    observed: "--weights-token-env {name}: {state}",
    remedy: "export {name} as the token the rollout server was started with",
    test: "tests/tuning/ranks/remote.sh::a_weights_token_that_is_not_set_is_refused",
};

pub static REMOTE_IMAGES: Cause = Cause {
    id: "remote-images",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the rollouts of prompt {index} through {url}",
    cause: "the prompt shows images, and a rollout or reference server is sent token ids alone",
    observed: "prompt {index}: {count} images",
    remedy: "train prompts with images without --rollout-server and with --reference local, or give prompts without images",
    test: "tests/tuning/ranks/remote.rs::tuning_ranks_remote_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static REMOTE_VERSION: Cause = Cause {
    id: "remote-version",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "pushing the weights of step {step} to {url}",
    cause: "the server answered that it holds version {held}, not the version {step} just sent: another run pushes to the same server",
    observed: "sent version {step}; the server holds {held}",
    remedy: "give every run a rollout server of its own",
    test: "tests/tuning/ranks/remote.rs::tuning_ranks_remote_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static REMOTE_UNFULL: Cause = Cause {
    id: "remote-unfull",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization with --rollout-server",
    cause: "the rollout server is pushed every step's weights as a checkpoint directory it loads, which a full-parameter run writes and an adapter run does not",
    observed: "--rollout-server without --full",
    remedy: "add --full, or leave --rollout-server out to sample the adapters locally",
    test: "tests/tuning/ranks/remote.sh::a_rollout_server_for_an_adapter_run_is_refused",
};

/// The rollout and reference servers a policy run reads.
pub static REMOTE: Operation = Operation {
    id: "ster.tune.remote",
    entries: &[],
    uses: &[],
    summary: "sample rollouts with the current policy on a rollout server and push it every step's weights, and score a frozen reference's log-probabilities on a reference server",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &REMOTE_UNREACHABLE,
        &REMOTE_REFUSED,
        &REMOTE_ANSWER,
        &WEIGHTS_TOKEN_ABSENT,
        &REMOTE_IMAGES,
        &REMOTE_VERSION,
        &REMOTE_UNFULL,
    ],
};

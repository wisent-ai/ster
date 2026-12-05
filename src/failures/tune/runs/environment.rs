//! How an environment `--environment` names fails
//! (src/tune/objective/grpo/reward/environment.rs): the address itself, the
//! HTTP exchange after every assistant turn, and an answer that is not
//! `{"observation": text or null, "done": bool, "reward": number}`.

use wisent_errors::{Cause, Code, Operation};

use super::policy::REWARD;
use super::DOCS;

const ASKING: &str = "asking the environment {url} for its answer to the conversation so far";
const READING: &str = "reading the environment's answer from {url}";
const SHAPE: &str = "have the environment answer a JSON object holding observation, the next user turn as text or null; done, true or false; and reward, the number the turn it just saw earned";

pub static ENVIRONMENT_NOT_HTTP: Cause = Cause {
    id: "environment-not-http",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the environment --environment names",
    cause: "the environment {value} is not an http:// or https:// address, and an environment is asked over HTTP after every assistant turn",
    observed: "--environment {value}",
    remedy: "give --environment the http(s):// address that takes the conversation as a JSON object of messages, each a [role, text] pair",
    test: "tests/tuning/environment/protocol.sh::an_environment_that_is_no_address_is_refused",
};

pub static ENVIRONMENT_UNREACHABLE: Cause = Cause {
    id: "environment-unreachable",
    code: Code::InfraDown,
    usage: false,
    exit: None,
    failed: ASKING,
    cause: "no answer came from the environment {url}: nothing listens there, its name does not resolve, or the connection broke",
    observed: "url: {url}; the client's error kind {kind}; it answered: {error}",
    remedy: "start the environment at {url} or name one that answers in --environment, then run again",
    test: "tests/tuning/environment/protocol.sh::an_environment_nothing_listens_at_is_refused",
};

pub static ENVIRONMENT_REFUSED: Cause = Cause {
    id: "environment-refused",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: ASKING,
    cause: "the environment {url} answered HTTP {status}, which says the request itself is wrong: it takes another body than an object of `messages` or another address",
    observed: concat!("HTTP {status}; ", crate::own_environment_prefix!(), "REWARD_BEARER {bearer}; the environment's body: {body}"),
    remedy: "name in --environment the address that takes an object of `messages`; the environment's body says what it expected",
    test: "tests/tuning/environment/protocol.sh::an_environment_answering_an_error_status_is_refused",
};

pub static ENVIRONMENT_UNAUTHORIZED: Cause = Cause {
    id: "environment-unauthorized",
    code: Code::Auth,
    usage: false,
    exit: None,
    failed: ASKING,
    cause: "the environment {url} answered HTTP {status}: it does not accept the bearer token sent, or wants one and none was sent",
    observed: concat!("HTTP {status}; ", crate::own_environment_prefix!(), "REWARD_BEARER {bearer}; the environment's body: {body}"),
    remedy: concat!("set ", crate::own_environment_prefix!(), "REWARD_BEARER to a token the environment at {url} accepts, then run again"),
    test: "tests/tuning/environment/protocol.sh::an_environment_refusing_the_bearer_is_refused",
};

pub static ENVIRONMENT_LIMITED: Cause = Cause {
    id: "environment-limited",
    code: Code::RateLimit,
    usage: false,
    exit: None,
    failed: ASKING,
    cause: "the environment {url} answered HTTP 429: it limits how often it is asked, and this run passed the limit",
    observed: "HTTP {status}; the environment's body: {body}",
    remedy: "run again after a while, or play fewer conversations per prompt (--group)",
    test: "tests/tuning/environment/protocol.sh::an_environment_limiting_requests_is_refused",
};

pub static ENVIRONMENT_FAILING: Cause = Cause {
    id: "environment-failing",
    code: Code::InfraDown,
    usage: false,
    exit: None,
    failed: ASKING,
    cause: "the environment {url} answered HTTP {status}: it failed on its side, so the request was right and the environment could not answer it",
    observed: "HTTP {status}; the environment's body: {body}",
    remedy: "run again once the environment at {url} serves; its own log says why it failed",
    test: "tests/tuning/environment/protocol.sh::an_environment_failing_on_its_side_is_refused",
};

pub static ENVIRONMENT_ANSWER_UNREADABLE: Cause = Cause {
    id: "environment-answer-unreadable",
    code: Code::InfraDown,
    usage: false,
    exit: None,
    failed: READING,
    cause: "the answer could not be read whole: the connection broke off midway, or its body does not decode as the Content-Encoding the environment declared",
    observed: "url: {url}; error kind {kind}; the client answered: {error}",
    remedy: "run again; when it repeats, check that the environment at {url} finishes its answers and encodes them as its Content-Encoding header says",
    test: "tests/tuning/environment/protocol.sh::an_environment_answer_that_does_not_decode_is_refused",
};

pub static ENVIRONMENT_NOT_TEXT: Cause = Cause {
    id: "environment-not-text",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: READING,
    cause: "the environment {url} answered bytes that are not UTF-8 text, and its answer is read from a JSON document",
    observed: "url: {url}; reading the answer as UTF-8: {error}",
    remedy: "name an environment in --environment that answers a JSON document",
    test: "tests/tuning/environment/protocol.sh::an_environment_answer_that_is_not_text_is_refused",
};

pub static ENVIRONMENT_NOT_JSON: Cause = Cause {
    id: "environment-not-json",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: READING,
    cause: "the environment {url} answered text that is not JSON, and its answer is read from a JSON document",
    observed: "answer ({size} bytes): {body}; the JSON reader stopped at line {line}, column {column}: {error}",
    remedy: "name an environment in --environment that answers a JSON document",
    test: "tests/tuning/environment/protocol.sh::an_environment_answer_that_is_not_json_is_refused",
};

pub static ENVIRONMENT_ANSWER_MALFORMED: Cause = Cause {
    id: "environment-answer-malformed",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "reading the environment's answer to assistant turn {turn} from {url}",
    cause: "the environment {url} answered without {field}",
    observed: "answer: {body}",
    remedy: SHAPE,
    test: "tests/tuning/environment/protocol.sh::an_environment_answer_of_another_shape_is_refused",
};

pub static ENVIRONMENT_REWARD_ABSENT: Cause = Cause {
    id: "environment-reward-absent",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "reading the environment's answer to assistant turn {turn} from {url}",
    cause: "the environment {url} answered without a number at /reward, and a reward that is missing is not zero",
    observed: "answer: {body}",
    remedy: "have the environment answer the reward the turn it just saw earned as a JSON number at /reward",
    test: "tests/tuning/environment/protocol.sh::an_environment_answer_without_a_reward_is_refused",
};

pub static ENVIRONMENT_OBSERVATION_ABSENT: Cause = Cause {
    id: "environment-observation-absent",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "reading the environment's answer to assistant turn {turn} from {url}",
    cause: "the environment {url} answered that the conversation goes on (done false) with no observation, so there is no user turn to continue it with",
    observed: "turn {turn} of at most {turns}; answer: {body}",
    remedy: "have the environment answer the next user turn as text at /observation whenever done is false, or done true to end the conversation",
    test: "tests/tuning/environment/protocol.sh::an_environment_going_on_without_an_observation_is_refused",
};

/// Asking the environment after every assistant turn of a policy-optimization
/// or `converse` conversation.
pub static ENVIRONMENT: Operation = Operation {
    id: "ster.tune.environment",
    entries: &[],
    uses: &[&REWARD],
    summary: "post the conversation so far to the environment --environment names after every assistant turn, and read its observation, whether the conversation is done, and the reward of the turn it saw; the bearer is read as the reward scorer reads it",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &ENVIRONMENT_NOT_HTTP,
        &ENVIRONMENT_UNREACHABLE,
        &ENVIRONMENT_REFUSED,
        &ENVIRONMENT_UNAUTHORIZED,
        &ENVIRONMENT_LIMITED,
        &ENVIRONMENT_FAILING,
        &ENVIRONMENT_ANSWER_UNREADABLE,
        &ENVIRONMENT_NOT_TEXT,
        &ENVIRONMENT_NOT_JSON,
        &ENVIRONMENT_ANSWER_MALFORMED,
        &ENVIRONMENT_REWARD_ABSENT,
        &ENVIRONMENT_OBSERVATION_ABSENT,
    ],
};

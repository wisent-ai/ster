//! How `ster serve` fails (src/serve): the address it listens at, and each
//! request it is sent that it cannot answer. A request's refusal is the
//! body of its HTTP answer; the server goes on answering the next.

use wisent_errors::{Cause, Code, Operation};

use super::super::model::weights::LOAD;
use super::DOCS;
use super::encode::ENCODE;
use super::engine::ENGINE;
use super::generate::GENERATE;

pub static LISTEN_UNBOUND: Cause = Cause {
    id: "listen-unbound",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "listening for generation requests at {address}",
    cause: "this machine would not bind the address: it is not one of this machine's, or another program holds its port",
    observed: "--listen {address}; the system answered: {error}",
    remedy: "give --listen an address of this machine with a free port, such as its loopback address and a port nothing else listens on",
    test: "tests/serve/serve.sh::an_address_this_machine_lacks_is_refused",
};

pub static REQUEST_UNREADABLE: Cause = Cause {
    id: "request-unreadable",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading a generation request to {route}",
    cause: "the request is not the HTTP request with a JSON object body {route} takes: {error}",
    observed: "{bytes} bytes of body",
    remedy: "send an HTTP/1.1 POST with Content-Length and a JSON object holding {required}",
    test: "tests/serve/serve.sh::a_body_that_is_not_json_is_refused",
};

pub static ROUTE_UNKNOWN: Cause = Cause {
    id: "route-unknown",
    code: Code::NotFound,
    usage: false,
    exit: None,
    failed: "answering {method} {path}",
    cause: "the server answers POST /v1/chat/completions, POST /v1/completions, POST /v1/embeddings, GET /v1/models, POST /v1/ster/sample, POST /v1/ster/score and POST /v1/ster/weights, and nothing else",
    observed: "{method} {path}",
    remedy: "send the request to one of those seven routes",
    test: "tests/serve/serve.sh::an_unknown_route_is_refused",
};

pub static FIELD_UNSUPPORTED: Cause = Cause {
    id: "field-unsupported",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading a generation request to {route}",
    cause: "{field} asks for {what}, which this server does not do, and answering without it would not be the answer asked for",
    observed: "{field}: {value}",
    remedy: "leave {field} out of the request",
    test: "tests/serve/serve.sh::a_request_for_echo_is_refused",
};

pub static BODY_TOO_LARGE: Cause = Cause {
    id: "body-too-large",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading a generation request to {path}",
    cause: "its body is {bytes} bytes, more than the {limit} bytes this server reads",
    observed: "Content-Length: {bytes}; --max-body-bytes {limit}",
    remedy: "send a body of at most {limit} bytes, or start the server with a larger --max-body-bytes",
    test: "tests/serve/serve.sh::a_body_past_the_limit_is_refused",
};

pub static TOKENS_UNFIT: Cause = Cause {
    id: "tokens-unfit",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the token ids of a request to {route}",
    cause: "{place} {found}, and this model reads ids 0 to {last} in sequences of at most {context} positions",
    observed: "{place}: {found}",
    remedy: "send ids the model's own tokenizer produced, in sequences its context holds",
    test: "tests/serve/serve.sh::a_token_past_the_vocabulary_is_refused",
};

pub static WEIGHTS_TOKEN_UNSET: Cause = Cause {
    id: "weights-token-unset",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "guarding the weights route with the bearer in {variable}",
    cause: "--weights-token-env names {variable}, and the environment holds no bearer under it, so no request could prove it may replace the served weights",
    observed: "--weights-token-env {variable}; {variable} is {state}",
    remedy: "export {variable} holding the bearer the trainer sends, or leave --weights-token-env out so every weights request is refused",
    test: "tests/serve/serve.sh::a_weights_bearer_variable_left_unset_is_refused",
};

pub static WEIGHTS_UNGUARDED: Cause = Cause {
    id: "weights-unguarded",
    code: Code::Auth,
    usage: false,
    exit: None,
    failed: "replacing the served weights",
    cause: "this server was started without --weights-token-env, so no bearer can prove a request may replace its weights, and it refuses every one",
    observed: "POST /v1/ster/weights; --weights-token-env not given",
    remedy: "start the server with --weights-token-env naming a variable that holds the bearer, and send it as Authorization: Bearer",
    test: "tests/serve/serve.sh::a_server_without_a_weights_bearer_refuses_every_weights_request",
};

pub static WEIGHTS_UNAUTHORIZED: Cause = Cause {
    id: "weights-unauthorized",
    code: Code::Auth,
    usage: false,
    exit: None,
    failed: "replacing the served weights",
    cause: "the request's Authorization {state}, and only the bearer in {variable} may replace the served weights",
    observed: "Authorization {state}",
    remedy: "send Authorization: Bearer with the value {variable} held when the server started",
    test: "tests/serve/serve.sh::a_weights_request_without_the_bearer_is_refused",
};

pub static WEIGHTS_VERSION_STALE: Cause = Cause {
    id: "weights-version-stale",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "replacing the served weights with policy version {version}",
    cause: "the served weights are already policy version {current}, and a replacement must carry a later one, so that every answer's version names one set of weights",
    observed: "version: {version}; served: {current}",
    remedy: "send a version above {current}",
    test: "tests/serve/serve.sh::a_weights_version_not_above_the_served_one_is_refused",
};

pub static LORA_UNREADABLE: Cause = Cause {
    id: "lora-unreadable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the served adapter {given}",
    cause: "a served adapter is the name requests choose it by and its path, name=path, and {given} {why}",
    observed: "--lora {given}",
    remedy: "give each served adapter as name=path, such as --lora calm=calm-adapter.json",
    test: "tests/serve/adapters.sh::a_served_adapter_without_its_name_is_refused",
};

pub static LORA_NAME_TAKEN: Cause = Cause {
    id: "lora-name-taken",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "serving the adapter {path} as {name}",
    cause: "{name} already names {taken}, and a request's model must choose one set of weights",
    observed: "--lora {name}={path}; {name} is {taken}",
    remedy: "give every served adapter a name of its own, other than the served model's id {model}",
    test: "tests/serve/adapters.sh::a_served_adapter_name_given_twice_is_refused",
};

pub static LORA_VISION: Cause = Cause {
    id: "lora-vision",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "serving the adapter {path}",
    cause: "it adapts the vision module {module}, and a request chooses an adapter set for the decoder's passes only; the image path keeps the adapters the model was loaded with",
    observed: "{path} adapts {module}",
    remedy: "serve an adapter trained on the decoder alone, or load this one with --adapter",
    test: "tests/serve/adapters.sh::a_served_adapter_on_the_vision_tower_is_refused",
};

/// `ster serve`: OpenAI-style completions of one model over HTTP.
pub static SERVE: Operation = Operation {
    id: "ster.serve",
    entries: &[concat!(crate::own_program!(), " serve")],
    uses: &[&LOAD, &ENCODE, &GENERATE, &ENGINE, &super::grammar::GRAMMAR],
    summary: "load one model, with its adapter when one is named and the adapters requests choose by name beside it, and answer OpenAI-style chat and text completion requests over HTTP through the generation engine, and the token-level sample, score and weights requests of distributed RL",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &LISTEN_UNBOUND,
        &REQUEST_UNREADABLE,
        &ROUTE_UNKNOWN,
        &FIELD_UNSUPPORTED,
        &BODY_TOO_LARGE,
        &TOKENS_UNFIT,
        &WEIGHTS_TOKEN_UNSET,
        &WEIGHTS_UNGUARDED,
        &WEIGHTS_UNAUTHORIZED,
        &WEIGHTS_VERSION_STALE,
        &LORA_UNREADABLE,
        &LORA_NAME_TAKEN,
        &LORA_VISION,
    ],
};

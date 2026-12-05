//! How a proof-carrying inference receipt fails (src/cert): `ster cert emit`
//! reading its concept policy, the vectors and hidden states it names and the
//! prawda proof it is handed, and refusing a response a concept stays above
//! its threshold in; `ster generate --cert-policy` clamping its hidden states
//! as it decodes and refusing the same way; `ster cert verify` refusing a
//! receipt whose hash, invariants or verdict do not hold. A file that cannot
//! be read or written, or is not JSON of its form, is the `ster.file` layer's
//! cause, and a steering artifact the `ster.steering.artifact` one's.

use wisent_errors::{Cause, Code, Operation};

use super::{file, steering};

/// What a concept policy is, for the `ster.file` refusals that name it.
pub const POLICY_FORM: &str =
    "the JSON object whose concepts each name concept_id, layer, vector_path and threshold";

/// What an activations file is, for the `ster.file` refusals that name it.
pub const ACTIVATIONS_FORM: &str = "the JSON `ster extract` writes";

/// What a receipt is, for the `ster.file` refusals that name it.
pub const RECEIPT_FORM: &str = "the wisent.inference-receipt.v1 JSON `ster cert emit` writes";

/// docs/guide/errors/cert.md, where these functionalities are listed.
const DOCS: &str = page!("cert");

pub static WEIGHTS_NONE: Cause = Cause {
    id: "cert-weights-none",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "hashing the model weights in {path}",
    cause: "the directory holds no .safetensors file, so no weights of the model are there to name it by",
    observed: "{path}: a directory of {count} entries, none ending in .safetensors",
    remedy: "name the model's weights file, or the directory its .safetensors shards are in, with --weights",
    test: "tests/cert/cli.sh::weights_that_hold_no_safetensors_are_refused",
};

pub static POLICY_MISSING: Cause = Cause {
    id: "cert-policy-missing",
    code: Code::NotFound,
    usage: false,
    exit: None,
    failed: "reading concept policy {path}",
    cause: "no file is there: nothing at {path} is the concept policy named",
    observed: "path: {path} ({state}); its directory {parent}; the system answered: {error}",
    remedy: "name the JSON file listing the concepts to certify with --policy (ster cert emit) or --cert-policy (ster generate); `ls -ln {parent}` shows what that directory holds",
    test: "tests/cert/cli.sh::a_missing_policy_is_refused",
};

pub static POLICY_EMPTY: Cause = Cause {
    id: "cert-policy-empty",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "checking concept policy {path}",
    cause: "the policy lists no concept, so a receipt of it would certify nothing",
    observed: "concepts: 0",
    remedy: "list at least one concept with its concept_id, layer, vector_path and threshold",
    test: "tests/cert/cli.sh::an_empty_policy_is_refused",
};

pub static POLICY_DUPLICATE: Cause = Cause {
    id: "cert-policy-duplicate",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "checking concept policy {path}",
    cause: "concept {concept} is listed twice at layer {layer}, so the receipt would name two bounds for one projection",
    observed: "concept_id: {concept}, layer: {layer}, entries {first} and {second}",
    remedy: "keep one entry for {concept} at layer {layer}, with the threshold that applies",
    test: "tests/cert/cli.sh::a_policy_naming_a_concept_twice_is_refused",
};

pub static VECTOR_LAYER_ABSENT: Cause = Cause {
    id: "cert-vector-layer-absent",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the vector of concept {concept} from {path}",
    cause: "the steering artifact holds no vector for layer {layer}, the layer the policy reads {concept} at",
    observed: "the artifact's layers: {layers}",
    remedy: "point {concept} at a layer its artifact steers, or train a vector for layer {layer} with ster vector train",
    test: "tests/cert/cli.sh::a_vector_absent_at_the_policy_layer_is_refused",
};

pub static VECTOR_ZERO: Cause = Cause {
    id: "cert-vector-zero",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "projecting the hidden state at layer {layer} onto the vector of {concept}",
    cause: "the vector has zero length, so no projection onto it exists to bound or clamp",
    observed: "squared norm: {norm}",
    remedy: "train the vector of {concept} again; a direction every value of which is 0 steers nothing",
    test: "tests/cert/cli.sh::an_empty_vector_is_refused",
};

pub static WIDTH_MISMATCH: Cause = Cause {
    id: "cert-width-mismatch",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "projecting the hidden state at layer {layer} onto the vector of {concept}",
    cause: "the hidden state and the vector differ in width, so they come from two models",
    observed: "hidden state: {width} values; vector: {vector_width} values",
    remedy: "certify {concept} with a vector trained on the model the activations were read from",
    test: "tests/cert/cli.sh::a_vector_of_another_width_is_refused",
};

pub static ACTIVATIONS_MISSING: Cause = Cause {
    id: "cert-activations-missing",
    code: Code::NotFound,
    usage: false,
    exit: None,
    failed: "reading activations {path}",
    cause: "no file is there: nothing at {path} is the activations file named",
    observed: "path: {path} ({state}); its directory {parent}; the system answered: {error}",
    remedy: "name the file ster extract wrote with --activations, or read the states from the model with --from-model; `ls -ln {parent}` shows what that directory holds",
    test: "tests/cert/cli.sh::missing_activations_are_refused",
};

pub static ACTIVATIONS_MODEL: Cause = Cause {
    id: "cert-activations-model",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading activations {path}",
    cause: "the activations were read from model {recorded}, and the receipt is for model {model}",
    observed: "model: {recorded}",
    remedy: "name the model the activations were read from with --model, or extract them again from {model}",
    test: "tests/cert/cli.sh::activations_read_from_another_model_are_refused",
};

pub static ACTIVATIONS_PROMPT: Cause = Cause {
    id: "cert-activations-prompt",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "finding the hidden states of the prompt in {prompt} among activations {path}",
    cause: "no record was read from that prompt: none holds exactly its text",
    observed: "{count} record(s); the prompt file holds {bytes} bytes",
    remedy: "run ster extract over the prompt's exact text, or name the prompt file the activations were read from",
    test: "tests/cert/cli.sh::activations_holding_no_record_of_the_prompt_are_refused",
};

pub static ACTIVATIONS_LAYER: Cause = Cause {
    id: "cert-activations-layer",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the hidden state concept {concept} is measured at",
    cause: "the prompt's record holds no hidden state for layer {layer}",
    observed: "its layers: {layers}",
    remedy: "extract the activations again with --layers naming {layer}",
    test: "tests/cert/cli.sh::activations_holding_no_state_at_the_layer_are_refused",
};

pub static STATE_NOT_FINITE: Cause = Cause {
    id: "cert-state-not-finite",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the hidden state at layer {layer}",
    cause: "value {position} of the state is not a finite number, so no projection of it is a number",
    observed: "value {position} of {width}: {value}",
    remedy: "read the states again at --precision f32; a state that overflowed cannot be certified",
    test: "tests/cert/clamp.sh::states_that_are_not_finite_are_refused",
};

pub static KERNEL_INCOMPLETE: Cause = Cause {
    id: "cert-kernel-incomplete",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "taking the prawda proof of concept_projection_clamp_v1",
    cause: "{why}",
    observed: "--spec-sha256 {spec}; --certificate-sha256 {certificate}; --proof-class {class}",
    remedy: "pass --spec-sha256 and --certificate-sha256 as `prawda attest SPEC --certificate CERTIFICATE --json` prints them, with the --proof-class prawda's build report gives the implementation ster runs, or none of the three",
    test: "tests/cert/clamp.sh::half_a_prawda_proof_is_refused",
};

pub static VERDICT_REFUSED: Cause = Cause {
    id: "cert-verdict-refused",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "certifying {response}",
    cause: "{count} concept(s) are above their threshold: {concepts}",
    observed: "verdict: refused; receipt {receipt_sha256} written to {output}",
    remedy: "do not deliver the response: {why}",
    test: "tests/cert/cli.sh::a_concept_above_its_threshold_is_refused_and_still_written",
};

pub static CLAMP_PRECISION: Cause = Cause {
    id: "cert-clamp-precision",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "clamping the hidden states of a generation at --precision {precision}",
    cause: "the clamped state is written back into the residual stream at {precision}, which keeps {bits} significant bits of each value, so the projection the model carries on can land farther from the threshold than the 1e-5 margin a receipt's bound is checked to",
    observed: "--precision {precision}: {bits} significant bits per value; f32 keeps {single}",
    remedy: "run ster generate --cert-policy at --precision f32",
    test: "tests/cert/clamp.sh::a_clamp_at_a_narrower_precision_is_refused",
};

pub static CLAMP_QUANTIZED: Cause = Cause {
    id: "cert-clamp-quantized",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "clamping the hidden states of a generation at --precision {precision}",
    cause: "--precision {precision} computes every state with the projections' weights quantized, and a receipt names the checkpoint's own weights, so the states it certifies are not the ones the named weights compute",
    observed: "--precision {precision}: projection weights held quantized",
    remedy: "run ster generate --cert-policy at --precision f32",
    test: "tests/cert/clamp.sh::a_clamp_on_quantized_weights_is_refused",
};

pub static RECEIPT_MISSING: Cause = Cause {
    id: "cert-receipt-missing",
    code: Code::NotFound,
    usage: false,
    exit: None,
    failed: "reading receipt {path}",
    cause: "no file is there: nothing at {path} is the receipt named",
    observed: "path: {path} ({state}); its directory {parent}; the system answered: {error}",
    remedy: "name the receipt ster cert emit wrote; `ls -ln {parent}` shows what that directory holds",
    test: "tests/cert/cli.sh::a_receipt_that_is_not_there_is_refused_naming_it",
};

pub static RECEIPT_INVALID: Cause = Cause {
    id: "cert-receipt-invalid",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "verifying receipt {path}",
    cause: "{count} fault(s): {faults}",
    observed: "receipt_sha256 written: {claimed}; recomputed: {recomputed}",
    remedy: "treat the receipt as no evidence: it was altered after it was written, or its emitter broke the receipt's invariants; emit it again with ster cert emit from the original inputs",
    test: "tests/cert/cli.sh::a_receipt_changed_after_it_was_hashed_is_named",
};

pub static SIGN_KEY_BLANK: Cause = Cause {
    id: "cert-sign-key-blank",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "choosing the signing key for the receipt",
    cause: "--sign-key is blank, so no key in Skarbiec is named to sign with",
    observed: "--sign-key \"{given}\"",
    remedy: "name a signing data key kept in Skarbiec (created with `skarbiec datakey new <id> --purpose sign`) with --sign-key, or omit --sign-key to write an unsigned receipt",
    test: "tests/cert/cli/signing.sh::a_blank_sign_key_is_refused",
};

pub static SIGNING_FAILED: Cause = Cause {
    id: "cert-signing-failed",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "signing the receipt with key {key_id} through Stado",
    cause: "{why}",
    observed: "--sign-key {key_id}",
    remedy: "ensure Stado's `signing` capability admits ster (`stado capabilities resolve signing --consumer ster`) and that key {key_id} exists in Skarbiec (`skarbiec datakey new {key_id} --purpose sign`)",
    test: "tests/cert/cli/signing.sh::a_failing_signing_capability_is_refused",
};

pub static PUBLIC_KEY_INVALID: Cause = Cause {
    id: "cert-public-key-invalid",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the Ed25519 public key given with --public-key",
    cause: "{why}",
    observed: "--public-key length: {length} characters",
    remedy: "pass the 32-byte Ed25519 public key in standard base64 as `skarbiec datakey new <id> --purpose sign` or `skarbiec datakey sign <id>` prints it",
    test: "tests/cert/cli/signing.sh::a_malformed_public_key_is_refused",
};

pub(super) mod operations;

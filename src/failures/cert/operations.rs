//! The operations a proof-carrying inference receipt is written or checked
//! in, each with the causes it can fail with.

use super::*;

/// Measuring a response's concept projections and writing its receipt.
pub static EMIT: Operation = Operation {
    id: "ster.cert.emit",
    entries: &["ster cert emit"],
    uses: &[&file::FILE, &steering::ARTIFACT],
    summary: "hash the model's weights, the prompt and the response, measure the projection of the prompt's hidden state at each policy layer onto its concept vector against its threshold, and write the wisent.inference-receipt.v1 receipt with its verdict (pass, or refused when a concept is above its threshold) and canonical SHA-256",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &POLICY_MISSING,
        &POLICY_EMPTY,
        &POLICY_DUPLICATE,
        &VECTOR_LAYER_ABSENT,
        &VECTOR_ZERO,
        &WIDTH_MISMATCH,
        &ACTIVATIONS_MISSING,
        &ACTIVATIONS_MODEL,
        &ACTIVATIONS_PROMPT,
        &ACTIVATIONS_LAYER,
        &STATE_NOT_FINITE,
        &KERNEL_INCOMPLETE,
        &VERDICT_REFUSED,
        &WEIGHTS_NONE,
        &SIGN_KEY_BLANK,
        &SIGNING_FAILED,
    ],
};

/// Clamping a generation's hidden states as it decodes and writing its
/// receipt.
pub static CLAMP: Operation = Operation {
    id: "ster.cert.clamp",
    entries: &[],
    uses: &[&file::FILE, &steering::ARTIFACT],
    summary: "read the concept policy and its vectors before any weight, clamp the hidden state at each policy layer to every concept's threshold at every position of every forward pass of the generation, hash the model's weights, the prompt and the generated response, and write the wisent.inference-receipt.v1 receipt with its verdict (pass, steered_pass when a clamp ran, or refused when a concept stays above its threshold) and canonical SHA-256",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &POLICY_MISSING,
        &POLICY_EMPTY,
        &POLICY_DUPLICATE,
        &VECTOR_LAYER_ABSENT,
        &VECTOR_ZERO,
        &WIDTH_MISMATCH,
        &CLAMP_PRECISION,
        &CLAMP_QUANTIZED,
        &STATE_NOT_FINITE,
        &KERNEL_INCOMPLETE,
        &VERDICT_REFUSED,
        &WEIGHTS_NONE,
        &SIGN_KEY_BLANK,
        &SIGNING_FAILED,
    ],
};

/// Checking a receipt someone hands over.
pub static VERIFY: Operation = Operation {
    id: "ster.cert.verify",
    entries: &["ster cert verify"],
    uses: &[&file::FILE],
    summary: "recompute a wisent.inference-receipt.v1 receipt's canonical SHA-256 and check its schema, that it carries no prompt or response text, every concept's bound against its numbers, and its verdict",
    docs: DOCS,
    warnings: &[],
    causes: &[&RECEIPT_MISSING, &RECEIPT_INVALID, &PUBLIC_KEY_INVALID],
};

pub(in crate::failures) static OPERATIONS: &[&Operation] = &[&EMIT, &VERIFY, &CLAMP];

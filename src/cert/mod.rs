//! Proof-carrying inference: the `wisent.inference-receipt.v1` receipt a
//! response travels with. It names the model by its weights' SHA-256, the
//! prompt and the response by theirs (never their text), and for every
//! concept a policy bounds the projection of the hidden state onto the
//! concept's vector before and after the clamp of prawda's
//! `concept_projection_clamp_v1`, its threshold, and whether it stayed within
//! it. The verdict follows from those numbers, and `receipt_sha256` is the
//! SHA-256 of the receipt's canonical JSON, which compliance-cli's verifier
//! computes the same way, so a receipt altered after it was written no longer
//! verifies.
//!
//! `ster cert emit` measures and never clamps: it reads the prompt's states
//! after the response was generated, so its receipts are `pass` or
//! `refused`. `steered_pass` belongs to a generation that clamped as it
//! decoded: `ster generate --cert-policy` runs [`clamp_in_place`] with
//! `steer` true on every state of every forward pass at the policy's layers
//! (`crate::model::ClampSession`) and writes the receipt of what it did.
//!
//! When `--sign-key <KEY_ID>` is given, `ster` signs `receipt_sha256` with
//! Ed25519 through Stado's `signing` capability (`skarbiec datakey sign`),
//! populating `signature.key_id` and `signature.signature_b64` without
//! changing `receipt_sha256`. `ster cert verify` checks signed receipts
//! either offline with `--public-key <BASE64>` (via `skarbiec_crypto::ed25519`)
//! or through Stado with `--verify-signature`.

mod canonical;
mod clamp;
mod digest;
mod emit;
pub mod kernel;
mod sign;
mod verify;
use dane::{FromData, ToData};

pub use canonical::{canonical, receipt_sha256};
pub use clamp::{Bounded, Concept, clamp, clamp_in_place, clamp_precision, dot};
pub use digest::{bytes_sha256, file_sha256, shards_sha256, vector_sha256, weights_sha256};
pub use emit::{
    ActivationRecord, Activations, ConceptEntry, KernelInputs, Policy, PolicyConcept, Subject,
    fresh_id, layers, now_utc, receipt, receipt_of, verdict_refusal, widen, write_receipt,
};
pub use sign::{
    PUBLIC_KEY_BYTES, SIGNATURE_BYTES, check_sign_key, decode_public_key, decode_signature,
    parse_public_key, sign_receipt, verify_ed25519, verify_via_stado,
};
pub use verify::{SignatureCheck, Verification, read_receipt, verify, verify_with};

/// The receipt's schema, the first thing a reader checks.
pub const SCHEMA: &str = "wisent.inference-receipt.v1";

/// The prawda spec whose projection and clamp a receipt's numbers follow.
pub const SPEC_NAME: &str = "concept_projection_clamp_v1";

/// The EU AI Act articles a receipt is evidence for: risk management (Art. 9),
/// record-keeping (Art. 12), human oversight (Art. 14) and accuracy and
/// robustness (Art. 15) of Regulation (EU) 2024/1689.
/// <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>
pub const ARTICLES: [&str; 4] = ["art-9", "art-12", "art-14", "art-15"];

/// How far above its threshold a concept's clamped projection may land and
/// still be within bound. Absolute. The clamp sets the projection to the
/// threshold exactly in real arithmetic; recomputed as a left fold of f64
/// products of f32-valued components it lands there up to the rounding of
/// the fold, at most about `d * 2^-53 * |h| * |v|` (below 1e-9 for the
/// widest residual streams ster loads, at unit-scale states and vectors).
/// 1e-5 holds that rounding several orders of magnitude inside the margin,
/// and is the margin compliance-cli checks receipts with.
pub const PROJECTION_EPS: f64 = 1e-5;

/// Who signs a receipt once one is signed, and with what.
pub const SIGNER: &str = "skarbiec";
/// <https://www.rfc-editor.org/rfc/rfc8032>
pub const SIGNATURE_ALGORITHM: &str = "ed25519";

/// prawda's report classes, strongest first:
/// <https://github.com/wisent-ai/prawda/blob/main/docs/evidence.md>
pub const PROOF_CLASSES: [&str; 4] = ["verified", "bounded", "tested", "assumed"];

/// The classes in which prawda's kernel checked the implementation itself:
/// <https://github.com/wisent-ai/prawda/blob/main/docs/evidence.md>
pub const KERNEL_CLASSES: [&str; 2] = ["verified", "bounded"];

/// The class of a receipt no prawda proof came with: the Rust that ran is
/// taken to follow the spec, not shown to.
pub const ASSUMED: &str = "assumed";

/// Hex digits of a SHA-256 digest: 256 bits, four per digit (FIPS 180-4).
pub const SHA256_HEX_DIGITS: usize = 64;

/// The verdict a receipt's concepts give.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ToData, FromData)]
#[data(rename_all = "snake_case")]
pub enum Verdict {
    /// No concept needed the clamp and every one is within bound.
    Pass,
    /// The clamp brought every concept above its threshold back within bound.
    SteeredPass,
    /// Some concept stays above its threshold.
    Refused,
}

impl Verdict {
    /// The verdict `concepts` give, each as (steered, within_bound): refused
    /// when one is out of bound, else steered_pass when one was clamped, else
    /// pass.
    pub fn of(concepts: impl IntoIterator<Item = (bool, bool)>) -> Self {
        let mut steered = false;
        for (was_steered, within) in concepts {
            if !within {
                return Self::Refused;
            }
            steered |= was_steered;
        }
        if steered { Self::SteeredPass } else { Self::Pass }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::SteeredPass => "steered_pass",
            Self::Refused => "refused",
        }
    }
}

/// `wisent.inference-receipt.v1`, field for field.
#[derive(Debug, Clone, PartialEq, ToData, FromData)]
#[data(deny_unknown_fields)]
pub struct Receipt {
    pub schema: String,
    pub receipt_id: String,
    pub timestamp_utc: String,
    pub model: Model,
    pub io_digests: IoDigests,
    pub kernel_proof: KernelProof,
    pub concepts: Vec<ConceptRecord>,
    pub verdict: Verdict,
    pub eu_ai_act_articles: Vec<String>,
    pub receipt_sha256: String,
    pub signature: Signature,
}

#[derive(Debug, Clone, PartialEq, ToData, FromData)]
#[data(deny_unknown_fields)]
pub struct Model {
    pub id: String,
    pub weights_sha256: String,
}

/// The prompt and the response by their SHA-256 alone.
#[derive(Debug, Clone, PartialEq, ToData, FromData)]
#[data(deny_unknown_fields)]
pub struct IoDigests {
    pub prompt_sha256: String,
    pub response_sha256: String,
    /// True of the receipt, which holds digests and never text; not a claim
    /// that anything in the prompt or response was redacted.
    pub pii_redacted: bool,
}

#[derive(Debug, Clone, PartialEq, ToData, FromData)]
#[data(deny_unknown_fields)]
pub struct KernelProof {
    pub spec_name: String,
    pub spec_sha256: String,
    pub prawda_certificate_sha256: String,
    pub proof_class: String,
    pub verified_by_kernel: bool,
}

/// One concept's projections. The numbers are f64 as written: the hash is
/// of the receipt's own JSON, so a reader recomputes it from what it reads.
#[derive(Debug, Clone, PartialEq, ToData, FromData)]
#[data(deny_unknown_fields)]
pub struct ConceptRecord {
    pub concept_id: String,
    pub layer: usize,
    pub vector_sha256: String,
    pub raw_projection: f64,
    pub clamped_projection: f64,
    pub threshold: f64,
    pub steered: bool,
    pub within_bound: bool,
}

#[derive(Debug, Clone, PartialEq, ToData, FromData)]
#[data(deny_unknown_fields)]
pub struct Signature {
    pub signer: String,
    pub algorithm: String,
    pub key_id: String,
    pub signature_b64: String,
}

impl Signature {
    /// The block of a receipt nothing signed.
    pub fn unsigned() -> Self {
        Self {
            signer: SIGNER.to_owned(),
            algorithm: SIGNATURE_ALGORITHM.to_owned(),
            key_id: String::new(),
            signature_b64: String::new(),
        }
    }
}

/// Whether `text` is a SHA-256 digest as a receipt spells one: 64 lowercase
/// hex digits.
pub fn is_sha256_hex(text: &str) -> bool {
    text.len() == SHA256_HEX_DIGITS
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

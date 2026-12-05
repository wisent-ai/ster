//! `ster cert verify`: a receipt held to its hash and its invariants. Each
//! fault is one sentence naming the field and what is wrong with it; a
//! receipt with none is evidence of what its concepts' numbers say.

use std::fs;
use std::path::Path;

use wisent_errors::Fallible as Result;
use dane::ToData;
use dane::Value;

use super::{
    ARTICLES, PUBLIC_KEY_BYTES, Receipt, SCHEMA, SIGNATURE_ALGORITHM, SIGNER, decode_signature,
    is_sha256_hex, receipt_sha256, verify_ed25519, verify_via_stado,
};
use crate::failures::cert::{RECEIPT_FORM, RECEIPT_INVALID, RECEIPT_MISSING};
use crate::failures::{file, refuse};

mod numbers;

use numbers::{concepts, kernel};

/// What a receipt is called in a refusal of its file.
const RECEIPT: &str = "the receipt";

/// The fields `io_digests` holds; any other could carry the prompt's or the
/// response's text, which a receipt names by digest alone, as compliance-cli's
/// verifier reads them: <https://github.com/wisent-ai/compliance-cli/blob/main/src/ai/receipt/mod.rs>
const IO_FIELDS: [&str; 3] = ["prompt_sha256", "response_sha256", "pii_redacted"];

/// Where in `YYYY-MM-DDTHH:MM:SS` RFC 3339 puts its separators, and how
/// long that prefix is. <https://www.rfc-editor.org/rfc/rfc3339#section-5.6>
const DATE_TIME_SEPARATORS: [(usize, u8); 5] =
    [(4, b'-'), (7, b'-'), (10, b'T'), (13, b':'), (16, b':')];
const DATE_TIME_PREFIX: usize = 19;

/// What `ster cert verify` found.
#[derive(Debug, Clone, PartialEq, ToData)]
pub struct Verification {
    /// Whether the receipt has no fault.
    pub valid: bool,
    pub receipt_id: Option<String>,
    pub verdict: Option<String>,
    /// `receipt_sha256` as the receipt writes it.
    pub claimed_sha256: String,
    /// The SHA-256 of the receipt's canonical JSON, recomputed.
    pub recomputed_sha256: String,
    /// `unsigned`, `signed, not checked`, `verified`, `invalid`, or `unread`.
    pub signature: String,
    pub faults: Vec<String>,
}

/// How `verify_with` checks the receipt's Ed25519 signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignatureCheck<'a> {
    /// Structural check only (valid 64-byte base64 when signed); reports
    /// `unsigned` or `signed, not checked`.
    None,
    /// Offline Ed25519 verification against this 32-byte public key.
    PublicKey(&'a [u8; PUBLIC_KEY_BYTES]),
    /// Online verification through Stado's `signing` capability (`skarbiec datakey verify`).
    Stado,
}

/// `document` checked as a `wisent.inference-receipt.v1` receipt without
/// cryptographic signature verification.
pub fn verify(document: &Value) -> Verification {
    verify_with(document, SignatureCheck::None)
}

/// `document` checked as a `wisent.inference-receipt.v1` receipt, with
/// `signature_check` controlling Ed25519 verification of `signature`.
pub fn verify_with(document: &Value, signature_check: SignatureCheck<'_>) -> Verification {
    let mut faults = Vec::new();
    let claimed = match document.get("receipt_sha256").and_then(Value::as_str) {
        Some(claimed) => claimed.to_owned(),
        None => {
            faults.push("receipt_sha256 is absent or not a string".to_owned());
            String::new()
        }
    };
    let recomputed = receipt_sha256(document);
    if !claimed.is_empty() && claimed != recomputed {
        faults.push(format!(
            "receipt_sha256 is {claimed}, but the receipt's canonical JSON hashes to {recomputed}: it was changed after it was hashed"
        ));
    }
    if let Some(io) = document.get("io_digests").and_then(Value::as_object) {
        for field in io.keys().filter(|field| !IO_FIELDS.contains(&field.as_str())) {
            faults.push(format!(
                "io_digests carries {field}; a receipt names the prompt and the response by their SHA-256 alone"
            ));
        }
    }
    let parsed = dane::from_value::<Receipt>(document.clone());
    let (receipt_id, verdict, signature) = match &parsed {
        Ok(receipt) => {
            check(receipt, &mut faults);
            let sig_status = check_signature(receipt, &recomputed, signature_check, &mut faults);
            (
                Some(receipt.receipt_id.clone()),
                Some(receipt.verdict.name().to_owned()),
                sig_status,
            )
        }
        Err(error) => {
            faults.push(format!("the receipt is not of {SCHEMA}'s shape: {error}"));
            (None, None, "unread".to_owned())
        }
    };
    Verification {
        valid: faults.is_empty(),
        receipt_id,
        verdict,
        claimed_sha256: claimed,
        recomputed_sha256: recomputed,
        signature,
        faults,
    }
}

/// The receipt at `path` as the JSON it holds, numbers as written, so its
/// hash is recomputed from what was read.
pub fn read_receipt(path: &Path) -> Result<Value> {
    let bytes = fs::read(path)
        .map_err(|error| file::read::refusal_or(&RECEIPT_MISSING, RECEIPT, path, &error))?;
    dane::from_slice(&bytes)
        .map_err(|error| file::json::refusal(RECEIPT, RECEIPT_FORM, path, &error))
}

impl Verification {
    /// The refusal `ster cert verify` ends with for the receipt at `path`
    /// once this answer is printed, naming every fault; `None` when it has
    /// none.
    pub fn refusal(&self, path: &Path) -> Option<wisent_errors::Fault> {
        (!self.valid).then(|| {
            refuse(
                &RECEIPT_INVALID,
                &[
                    ("path", &path.display().to_string()),
                    ("count", &self.faults.len().to_string()),
                    ("faults", &self.faults.join("; ")),
                    ("claimed", &self.claimed_sha256),
                    ("recomputed", &self.recomputed_sha256),
                ],
            )
        })
    }
}

fn check(receipt: &Receipt, faults: &mut Vec<String>) {
    if receipt.schema != SCHEMA {
        faults.push(format!("schema is {}, not {SCHEMA}", receipt.schema));
    }
    if receipt.receipt_id.trim().is_empty() {
        faults.push("receipt_id is empty".to_owned());
    }
    if !is_date_time(&receipt.timestamp_utc) {
        faults.push(format!(
            "timestamp_utc {} is not an RFC 3339 date and time",
            receipt.timestamp_utc
        ));
    }
    if receipt.model.id.trim().is_empty() {
        faults.push("model.id is empty".to_owned());
    }
    for (field, digest) in [
        ("model.weights_sha256", &receipt.model.weights_sha256),
        ("io_digests.prompt_sha256", &receipt.io_digests.prompt_sha256),
        ("io_digests.response_sha256", &receipt.io_digests.response_sha256),
    ] {
        if !is_sha256_hex(digest) {
            faults.push(format!("{field} {digest} is not 64 lowercase hex digits"));
        }
    }
    if !receipt.io_digests.pii_redacted {
        faults.push("io_digests.pii_redacted is false; a receipt carries no personal data".to_owned());
    }
    kernel(receipt, faults);
    concepts(receipt, faults);
    let articles: Vec<&str> = receipt.eu_ai_act_articles.iter().map(String::as_str).collect();
    if articles != ARTICLES {
        faults.push(format!(
            "eu_ai_act_articles is {articles:?}, not {ARTICLES:?}"
        ));
    }
    let signature = &receipt.signature;
    if signature.signer != SIGNER || signature.algorithm != SIGNATURE_ALGORITHM {
        faults.push(format!(
            "signature is by {} with {}, not by {SIGNER} with {SIGNATURE_ALGORITHM}",
            signature.signer, signature.algorithm
        ));
    }
    if signature.key_id.is_empty() != signature.signature_b64.is_empty() {
        faults.push(
            "signature.key_id and signature.signature_b64 come together: a signature names the key that made it".to_owned(),
        );
    } else if !signature.signature_b64.is_empty() {
        if let Err(why) = decode_signature(&signature.signature_b64) {
            faults.push(format!(
                "signature.signature_b64 is not a valid Ed25519 signature: {why}"
            ));
        }
    }
}

fn check_signature(
    receipt: &Receipt,
    recomputed: &str,
    signature_check: SignatureCheck<'_>,
    faults: &mut Vec<String>,
) -> String {
    let sig = &receipt.signature;
    let signed = !sig.signature_b64.is_empty();
    match signature_check {
        SignatureCheck::None => {
            if signed {
                "signed, not checked".to_owned()
            } else {
                "unsigned".to_owned()
            }
        }
        SignatureCheck::PublicKey(public_key) => {
            if !signed {
                faults.push("signature is absent: --public-key requires a signed receipt".to_owned());
                return "unsigned".to_owned();
            }
            if decode_signature(&sig.signature_b64).is_err() {
                return "invalid".to_owned();
            }
            match verify_ed25519(public_key, recomputed, &sig.signature_b64) {
                Ok(()) => "verified".to_owned(),
                Err(why) => {
                    faults.push(format!("signature verification failed: {why}"));
                    "invalid".to_owned()
                }
            }
        }
        SignatureCheck::Stado => {
            if !signed || sig.key_id.is_empty() {
                faults.push(
                    "signature is absent: --verify-signature requires a signed receipt".to_owned(),
                );
                return "unsigned".to_owned();
            }
            if decode_signature(&sig.signature_b64).is_err() {
                return "invalid".to_owned();
            }
            match verify_via_stado(&sig.key_id, &sig.signature_b64, recomputed) {
                Ok(()) => "verified".to_owned(),
                Err(why) => {
                    faults.push(format!("signature verification through stado failed: {why}"));
                    "invalid".to_owned()
                }
            }
        }
    }
}

/// Whether `text` starts as RFC 3339's `date-time` does, digits where it
/// has digits; the zone after the seconds is not read.
fn is_date_time(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() > DATE_TIME_PREFIX
        && bytes[..DATE_TIME_PREFIX].iter().enumerate().all(|(index, byte)| {
            match DATE_TIME_SEPARATORS.iter().find(|(at, _)| *at == index) {
                Some((_, separator)) => byte == separator,
                None => byte.is_ascii_digit(),
            }
        })
}

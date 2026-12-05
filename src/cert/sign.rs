//! Ed25519 signing and verification of `wisent.inference-receipt.v1`
//! receipts (RFC 8032 section 5.1).
//!
//! Signing hands `receipt_sha256` to Stado's `signing` capability
//! (`stado capabilities call signing --operation sign --consumer ster --json`),
//! which runs Skarbiec's `datakey sign <key_id>` with a key the vault keeps
//! and never hands out, recording the use in its audit journal. Verification
//! checks an Ed25519 signature either offline against a 32-byte public key
//! (`skarbiec_crypto::ed25519::verify_strict`) or through Stado's `signing`
//! capability (`--operation verify`).

use std::process::Command;

use baza64::Engine;
use dane::{Value, json};
use skarbiec_crypto::ed25519;
use wisent_errors::Fallible as Result;

use super::{Receipt, SIGNATURE_ALGORITHM, SIGNER, Signature};
use crate::failures::cert::{PUBLIC_KEY_INVALID, SIGN_KEY_BLANK, SIGNING_FAILED};
use crate::failures::refuse;

/// The consumer Ster asks Stado's capabilities as, as Stado's service
/// directory names it.
const CONSUMER: &str = crate::own_id!();

/// Bytes of an Ed25519 signature.
/// <https://www.rfc-editor.org/rfc/rfc8032#section-5.1.6>
pub const SIGNATURE_BYTES: usize = 64;

/// Bytes of an Ed25519 public key.
/// <https://www.rfc-editor.org/rfc/rfc8032#section-5.1.5>
pub const PUBLIC_KEY_BYTES: usize = 32;

/// Rejects an empty or whitespace-only `--sign-key` before any model weight
/// or policy is read.
pub fn check_sign_key(key_id: &str) -> Result<&str> {
    let trimmed = key_id.trim();
    if trimmed.is_empty() {
        return Err(refuse(&SIGN_KEY_BLANK, &[("given", key_id)]));
    }
    Ok(trimmed)
}

/// Decodes a 32-byte Ed25519 public key from standard base64 (RFC 4648).
pub fn decode_public_key(encoded: &str) -> std::result::Result<[u8; PUBLIC_KEY_BYTES], String> {
    let trimmed = encoded.trim();
    let bytes = baza64::engine::general_purpose::STANDARD
        .decode(trimmed)
        .map_err(|error| format!("it is not standard base64 ({error})"))?;
    <[u8; PUBLIC_KEY_BYTES]>::try_from(bytes.as_slice())
        // discarded: a slice of the wrong length is the only way this conversion fails, and the length is said.
        .map_err(|_| format!("it is {} bytes, not {PUBLIC_KEY_BYTES}", bytes.len()))
}

/// Parses `--public-key` as a 32-byte Ed25519 public key, refusing malformed
/// input before reading the receipt.
pub fn parse_public_key(encoded: &str) -> Result<[u8; PUBLIC_KEY_BYTES]> {
    let trimmed = encoded.trim();
    decode_public_key(trimmed).map_err(|why| {
        refuse(
            &PUBLIC_KEY_INVALID,
            &[("why", &why), ("length", &trimmed.len().to_string())],
        )
    })
}

/// Decodes a 64-byte Ed25519 signature from standard base64 (RFC 4648).
pub fn decode_signature(encoded: &str) -> std::result::Result<[u8; SIGNATURE_BYTES], String> {
    let bytes = baza64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|error| format!("it is not standard base64 ({error})"))?;
    <[u8; SIGNATURE_BYTES]>::try_from(bytes.as_slice())
        // discarded: a slice of the wrong length is the only way this conversion fails, and the length is said.
        .map_err(|_| format!("it is {} bytes, not {SIGNATURE_BYTES}", bytes.len()))
}

/// Verifies `signature_b64` against `receipt_sha256` under `public_key` using
/// strict RFC 8032 Ed25519 verification (rejecting small-order points).
pub fn verify_ed25519(
    public_key: &[u8; PUBLIC_KEY_BYTES],
    receipt_sha256: &str,
    signature_b64: &str,
) -> std::result::Result<(), String> {
    let signature = decode_signature(signature_b64)?;
    if ed25519::verify_strict(public_key, receipt_sha256.as_bytes(), &signature) {
        Ok(())
    } else {
        Err("the Ed25519 signature does not verify against receipt_sha256 under the public key".to_owned())
    }
}

/// Invokes `stado capabilities call signing --operation <operation> --consumer ster --json`
/// with `request` on standard input and returns the parsed JSON envelope.
fn call_signing(operation: &str, request: &Value) -> std::result::Result<Value, String> {
    let program = stado_program::program();
    let mut command = Command::new(&program);
    command.args([
        "capabilities",
        "call",
        "signing",
        "--operation",
        operation,
        "--consumer",
        CONSUMER,
        "--json",
    ]);
    let body = request.to_string();
    let output = stado_wait::output_with_input(&mut command, body.as_bytes()).map_err(|error| {
        format!(
            "{} capabilities call signing --operation {operation} could not run: {error}",
            program.display()
        )
    })?;
    let printed = String::from_utf8_lossy(&output.stdout);
    // discarded: non-JSON stdout is reported verbatim below via `printed` or stderr when command fails.
    let envelope = dane::from_slice::<Value>(&output.stdout).ok();
    if !output.status.success() {
        let detail = envelope
            .as_ref()
            .and_then(|value| value.get("message"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|message| !message.is_empty())
            .map(str::to_owned)
            // fallback: when the failing JSON envelope carries no `message`, report raw stderr or stdout verbatim.
            .unwrap_or_else(|| {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let stderr = stderr.trim();
                if !stderr.is_empty() {
                    stderr.to_owned()
                } else {
                    printed.trim().to_owned()
                }
            });
        return Err(format!(
            "{} capabilities call signing --operation {operation} exited {}: {detail}",
            program.display(),
            output.status
        ));
    }
    envelope.ok_or_else(|| {
        format!(
            "{} capabilities call signing --operation {operation} printed what is not JSON: {}",
            program.display(),
            printed.trim()
        )
    })
}

/// Signs `receipt.receipt_sha256` with `key_id` through Stado's `signing`
/// capability, verifies the returned Ed25519 signature against the returned
/// public key, fills `receipt.signature`, and returns the base64 public key.
/// `receipt.receipt_sha256` is unchanged because `signature` is outside the
/// canonical digest.
pub fn sign_receipt(receipt: &mut Receipt, key_id: &str) -> Result<String> {
    let key_id = check_sign_key(key_id)?;
    let request = json!({
        "key_id": key_id,
        "message": receipt.receipt_sha256,
    });
    let envelope = call_signing("sign", &request)
        .map_err(|why| refuse(&SIGNING_FAILED, &[("key_id", key_id), ("why", &why)]))?;
    // fallback: direct signing providers return fields at top level while Stado wraps them under `answer`.
    let answer = envelope.get("answer").unwrap_or(&envelope);
    let signature_b64 = answer["signature"]
        .as_str()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            refuse(
                &SIGNING_FAILED,
                &[
                    ("key_id", key_id),
                    ("why", "stado's signing answer carried no signature"),
                ],
            )
        })?;
    let public_key_b64 = answer["public_key"]
        .as_str()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            refuse(
                &SIGNING_FAILED,
                &[
                    ("key_id", key_id),
                    ("why", "stado's signing answer carried no public_key"),
                ],
            )
        })?;
    let public_key = decode_public_key(public_key_b64).map_err(|why| {
        refuse(
            &SIGNING_FAILED,
            &[
                ("key_id", key_id),
                ("why", &format!("stado returned an invalid public_key: {why}")),
            ],
        )
    })?;
    verify_ed25519(&public_key, &receipt.receipt_sha256, signature_b64).map_err(|why| {
        refuse(
            &SIGNING_FAILED,
            &[
                ("key_id", key_id),
                (
                    "why",
                    &format!("stado returned a signature that failed self-verification: {why}"),
                ),
            ],
        )
    })?;
    let signer = envelope["provider"]
        .as_str()
        .filter(|value| !value.is_empty())
        // fallback: when the Stado envelope omits `provider`, record the declared default signer `SIGNER` ("skarbiec").
        .unwrap_or(SIGNER);
    receipt.signature = Signature {
        signer: signer.to_owned(),
        algorithm: SIGNATURE_ALGORITHM.to_owned(),
        key_id: key_id.to_owned(),
        signature_b64: signature_b64.to_owned(),
    };
    Ok(public_key_b64.to_owned())
}

/// Verifies `signature_b64` over `receipt_sha256` against `key_id` through
/// Stado's `signing` capability (`skarbiec datakey verify`).
pub fn verify_via_stado(
    key_id: &str,
    signature_b64: &str,
    receipt_sha256: &str,
) -> std::result::Result<(), String> {
    let request = json!({
        "key_id": key_id,
        "signature": signature_b64,
        "message": receipt_sha256,
    });
    let envelope = call_signing("verify", &request)?;
    // fallback: direct signing providers return fields at top level while Stado wraps them under `answer`.
    let answer = envelope.get("answer").unwrap_or(&envelope);
    if answer["ok"] == Value::Bool(true) && answer["verified"] == Value::Bool(true) {
        Ok(())
    } else {
        Err(format!(
            "stado's signing verify answer did not confirm the signature: {answer}"
        ))
    }
}

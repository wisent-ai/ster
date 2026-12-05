//! The receipt `ster cert emit` and `ster generate --cert-policy` build: its
//! prawda proof, its subject, its numbers and hash, its timestamp, the file
//! it is written to, and the refusal a refused verdict ends a command with.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use wisent_errors::Fallible as Result;

use super::super::clamp::{Bounded, Concept, clamp};
use super::super::digest::vector_sha256;
use super::super::{
    ARTICLES, ASSUMED, ConceptRecord, IoDigests, KERNEL_CLASSES, KernelProof, Model,
    PROOF_CLASSES, Receipt, SCHEMA, SPEC_NAME, Signature, Verdict, is_sha256_hex,
};
use super::ConceptEntry;
use crate::chat::jinja::calendar::civil_from_days;
use crate::failures::cert as causes;
use crate::failures::{file, refuse};

/// What a written receipt is called in a refusal of its file.
const RECEIPT: &str = "the receipt";

/// Seconds in a POSIX day: the epoch counts no leap seconds.
/// <https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/V1_chap04.html#tag_04_19>
const SECONDS_PER_DAY: i64 = 86_400;
/// <https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/V1_chap04.html#tag_04_19>
const SECONDS_PER_HOUR: i64 = 3_600;
/// <https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/V1_chap04.html#tag_04_19>
const SECONDS_PER_MINUTE: i64 = 60;

/// The prawda proof `ster cert emit` is handed: the digests `prawda attest`
/// prints and the class prawda's report gives the implementation that ran.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KernelInputs {
    pub spec_sha256: Option<String>,
    pub certificate_sha256: Option<String>,
    pub proof_class: Option<String>,
}

impl KernelInputs {
    /// The receipt's `kernel_proof`. When no override flags are given, uses
    /// the embedded `prawda build` proof (`super::super::kernel`, class
    /// `verified`) for the generated kernel that `clamp` actually runs.
    /// Explicit flags override it after validating completeness and hex form.
    pub fn proof(&self) -> Result<KernelProof> {
        // fallback: a proof field not given is shown as absent in the refusal.
        let shown = |given: &Option<String>| given.clone().unwrap_or_else(|| "absent".to_owned());
        let refused = |why: String| {
            refuse(
                &causes::KERNEL_INCOMPLETE,
                &[
                    ("why", &why),
                    ("spec", &shown(&self.spec_sha256)),
                    ("certificate", &shown(&self.certificate_sha256)),
                    ("class", &shown(&self.proof_class)),
                ],
            )
        };
        if self.spec_sha256.is_none() && self.certificate_sha256.is_none() && self.proof_class.is_none() {
            return Ok(KernelProof {
                spec_name: SPEC_NAME.to_owned(),
                spec_sha256: super::super::kernel::SPEC_SHA256.to_owned(),
                prawda_certificate_sha256: super::super::kernel::CERTIFICATE_SHA256.to_owned(),
                proof_class: super::super::kernel::PROOF_CLASS.to_owned(),
                verified_by_kernel: KERNEL_CLASSES.contains(&super::super::kernel::PROOF_CLASS),
            });
        }
        // fallback: no proof class given with explicit digests defaults to `assumed`.
        let class = self.proof_class.as_deref().unwrap_or(ASSUMED);
        if !PROOF_CLASSES.contains(&class) {
            return Err(refused(format!(
                "{class} is not one of prawda's report classes ({})",
                PROOF_CLASSES.join(", ")
            )));
        }
        let (spec, certificate) = match (&self.spec_sha256, &self.certificate_sha256) {
            (Some(spec), Some(certificate)) => (spec.clone(), certificate.clone()),
            (None, None) if class == ASSUMED => (String::new(), String::new()),
            (None, None) => {
                return Err(refused(format!(
                    "proof class {class} needs the prawda digests it was reported for, and none were given"
                )));
            }
            _ => {
                return Err(refused(
                    "--spec-sha256 and --certificate-sha256 come together: one names the spec, the other the certificate prawda checked against it".to_owned(),
                ));
            }
        };
        for (flag, digest) in [("--spec-sha256", &spec), ("--certificate-sha256", &certificate)] {
            if !digest.is_empty() && !is_sha256_hex(digest) {
                return Err(refused(format!(
                    "{flag} {digest} is not a SHA-256 digest of 64 lowercase hex digits"
                )));
            }
        }
        Ok(KernelProof {
            spec_name: SPEC_NAME.to_owned(),
            spec_sha256: spec,
            prawda_certificate_sha256: certificate,
            proof_class: class.to_owned(),
            verified_by_kernel: KERNEL_CLASSES.contains(&class),
        })
    }
}

/// What a receipt is about, by digest.
#[derive(Debug, Clone, PartialEq)]
pub struct Subject {
    pub model_id: String,
    pub weights_sha256: String,
    pub prompt_sha256: String,
    pub response_sha256: String,
}

/// The receipt of `concepts` measured on `states` (from [`widen`]), with
/// `receipt_sha256` set. `steer` is [`clamp`]'s: `ster cert emit` passes
/// false, because it reads states after the response was generated; true
/// is the clamp of one state, which a generation runs on every state it
/// decodes (`crate::model::ClampSession`) and certifies with [`receipt_of`].
pub fn receipt(
    subject: Subject,
    kernel_proof: KernelProof,
    concepts: &[ConceptEntry],
    states: &BTreeMap<usize, Vec<f64>>,
    steer: bool,
    receipt_id: String,
    timestamp_utc: String,
) -> Receipt {
    let measured: Vec<Concept> = concepts.iter().map(ConceptEntry::concept).collect();
    let bounded = clamp(states, &measured, steer);
    receipt_of(subject, kernel_proof, concepts, &bounded, receipt_id, timestamp_utc)
}

/// The receipt of `concepts` with `bounded` the numbers each one's clamp
/// gave (in `concepts`' order), with `receipt_sha256` set: [`receipt`]'s
/// measurement of one state, or what a generation's clamp traced across
/// every state it decoded.
pub fn receipt_of(
    subject: Subject,
    kernel_proof: KernelProof,
    concepts: &[ConceptEntry],
    bounded: &[Bounded],
    receipt_id: String,
    timestamp_utc: String,
) -> Receipt {
    assert_eq!(
        concepts.len(),
        bounded.len(),
        "a receipt gives every concept the numbers its own clamp gave"
    );
    let records: Vec<ConceptRecord> = concepts
        .iter()
        .zip(bounded)
        .map(|(concept, bounded)| ConceptRecord {
            concept_id: concept.concept_id.clone(),
            layer: concept.layer,
            vector_sha256: vector_sha256(&concept.vector),
            raw_projection: bounded.raw_projection,
            clamped_projection: bounded.clamped_projection,
            threshold: concept.threshold,
            steered: bounded.steered,
            within_bound: bounded.within_bound,
        })
        .collect();
    let verdict = Verdict::of(records.iter().map(|record| (record.steered, record.within_bound)));
    let mut receipt = Receipt {
        schema: SCHEMA.to_owned(),
        receipt_id,
        timestamp_utc,
        model: Model {
            id: subject.model_id,
            weights_sha256: subject.weights_sha256,
        },
        io_digests: IoDigests {
            prompt_sha256: subject.prompt_sha256,
            response_sha256: subject.response_sha256,
            // True of the receipt, which holds digests and never text; not a
            // claim that ster redacted anything in the prompt or response.
            pii_redacted: true,
        },
        kernel_proof,
        concepts: records,
        verdict,
        eu_ai_act_articles: ARTICLES.iter().map(|article| (*article).to_owned()).collect(),
        receipt_sha256: String::new(),
        signature: Signature::unsigned(),
    };
    receipt.receipt_sha256 = super::super::receipt_sha256(&crate::json::value(&receipt));
    receipt
}

/// A receipt id no other receipt has: 128 random bits as 32 hex digits.
pub fn fresh_id() -> String {
    format!("{:032x}", los::random::<u128>())
}

/// Now in UTC as RFC 3339 (`2026-11-18T23:59:00Z`), to the second.
/// <https://www.rfc-editor.org/rfc/rfc3339#section-5.6>
pub fn now_utc() -> String {
    // fallback: a clock set before 1970 stamps the epoch, which the
    // receipt's reader sees as the wrong time it is; the hash still holds.
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        // fallback: the epoch, for a clock set before 1970, as said above.
        .map_or(0, |since| since.as_secs())
        .min(i64::MAX as u64) as i64;
    let (year, month, day) = civil_from_days(seconds.div_euclid(SECONDS_PER_DAY));
    let time = seconds.rem_euclid(SECONDS_PER_DAY);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        time / SECONDS_PER_HOUR,
        (time % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE,
        time % SECONDS_PER_MINUTE
    )
}

/// Writes `receipt` to `path` as its canonical JSON.
pub fn write_receipt(receipt: &Receipt, path: &Path) -> Result<()> {
    let left = "no receipt was written there";
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        // lifetime: the directory of the receipt the caller names, kept as the caller's.
        fs::create_dir_all(parent).map_err(|error| {
            file::write::refusal("creating the directory of", RECEIPT, path, left, &error)
        })?;
    }
    let text = super::super::canonical(&crate::json::value(receipt));
    // lifetime: the receipt the caller names, kept as evidence until the caller removes it.
    fs::write(path, text.into_bytes())
        .map_err(|error| file::write::refusal("writing", RECEIPT, path, left, &error))
}

/// Why a response `ster cert emit` refused must not be delivered, and what
/// to do instead.
const MEASURED_REFUSAL: &str = "ster cert emit measures and never clamps, so the model read the prompt with these concepts above their thresholds; answer it another way, or certify under a policy whose thresholds the model's states meet";

/// Why a response `ster generate --cert-policy` refused was not delivered,
/// and what to do instead. A clamp alone puts its concept's projection at
/// the threshold, so only another concept's clamp at the same layer, along
/// a direction not orthogonal to it, moves it back above.
const CLAMPED_REFUSAL: &str = "ster generate clamped every state it decoded and printed no response, but a later concept's clamp at the same layer pushed these back above their thresholds; give concepts that share a layer directions that do not move each other's projections, or bound them at different layers";

/// The refusal a command ends with once a receipt whose verdict is refused
/// was written (to `output`, or printed only) for `response` (what the
/// response is, in words): the response must not be delivered. `clamped`
/// says whether the states were clamped as the response was generated
/// (`ster generate --cert-policy`) or measured after it (`ster cert emit`).
/// `None` for any other verdict.
pub fn verdict_refusal(
    receipt: &Receipt,
    response: &str,
    output: Option<&Path>,
    clamped: bool,
) -> Option<wisent_errors::Fault> {
    if receipt.verdict != Verdict::Refused {
        return None;
    }
    let above: Vec<String> = receipt
        .concepts
        .iter()
        .filter(|concept| !concept.within_bound)
        .map(|concept| {
            format!(
                "{} at layer {} ({} above {})",
                concept.concept_id, concept.layer, concept.clamped_projection, concept.threshold
            )
        })
        .collect();
    // fallback: a run given no output path wrote its receipt to standard output only.
    let written = output.map_or_else(|| "standard output only".to_owned(), |path| path.display().to_string());
    Some(refuse(
        &causes::VERDICT_REFUSED,
        &[
            ("response", response),
            ("count", &above.len().to_string()),
            ("concepts", &above.join("; ")),
            ("receipt_sha256", &receipt.receipt_sha256),
            ("output", &written),
            ("why", if clamped { CLAMPED_REFUSAL } else { MEASURED_REFUSAL }),
        ],
    ))
}

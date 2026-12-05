//! A receipt's numbers held to each other: its kernel proof against its
//! class, and each concept's projections, bound and steering against its
//! threshold, the verdict against them all.

use std::collections::BTreeMap;

use super::super::{
    ASSUMED, KERNEL_CLASSES, PROJECTION_EPS, PROOF_CLASSES, Receipt, SPEC_NAME, Verdict,
    is_sha256_hex,
};

pub(super) fn kernel(receipt: &Receipt, faults: &mut Vec<String>) {
    let proof = &receipt.kernel_proof;
    if proof.spec_name != SPEC_NAME {
        faults.push(format!(
            "kernel_proof.spec_name is {}, not {SPEC_NAME}",
            proof.spec_name
        ));
    }
    let class = proof.proof_class.as_str();
    if !PROOF_CLASSES.contains(&class) {
        faults.push(format!(
            "kernel_proof.proof_class {class} is not one of {}",
            PROOF_CLASSES.join(", ")
        ));
    }
    for (field, digest) in [
        ("kernel_proof.spec_sha256", &proof.spec_sha256),
        ("kernel_proof.prawda_certificate_sha256", &proof.prawda_certificate_sha256),
    ] {
        if !digest.is_empty() && !is_sha256_hex(digest) {
            faults.push(format!("{field} {digest} is neither empty nor 64 lowercase hex digits"));
        }
    }
    let (spec, certificate) = (proof.spec_sha256.is_empty(), proof.prawda_certificate_sha256.is_empty());
    if spec != certificate {
        faults.push(
            "kernel_proof.spec_sha256 and prawda_certificate_sha256 come together: one names the spec, the other its certificate".to_owned(),
        );
    }
    if spec && certificate && class != ASSUMED {
        faults.push(format!(
            "kernel_proof.proof_class is {class} with no prawda digests; without them it is {ASSUMED}"
        ));
    }
    let checked = KERNEL_CLASSES.contains(&class);
    if proof.verified_by_kernel != checked {
        faults.push(format!(
            "kernel_proof.verified_by_kernel is {}, and proof class {class} says {checked}",
            proof.verified_by_kernel
        ));
    }
}

pub(super) fn concepts(receipt: &Receipt, faults: &mut Vec<String>) {
    if receipt.concepts.is_empty() {
        faults.push("concepts is empty; a receipt certifies at least one".to_owned());
    }
    let mut steered_at: BTreeMap<usize, usize> = BTreeMap::new();
    for concept in &receipt.concepts {
        if concept.steered {
            *steered_at.entry(concept.layer).or_default() += 1;
        }
    }
    for (index, concept) in receipt.concepts.iter().enumerate() {
        let name = format!("concepts[{index}] ({} at layer {})", concept.concept_id, concept.layer);
        if concept.concept_id.trim().is_empty() {
            faults.push(format!("{name}: concept_id is empty"));
        }
        if receipt.concepts[..index]
            .iter()
            .any(|earlier| earlier.concept_id == concept.concept_id && earlier.layer == concept.layer)
        {
            faults.push(format!("{name}: listed twice"));
        }
        if !is_sha256_hex(&concept.vector_sha256) {
            faults.push(format!(
                "{name}: vector_sha256 {} is not 64 lowercase hex digits",
                concept.vector_sha256
            ));
        }
        let within = concept.clamped_projection <= concept.threshold + PROJECTION_EPS;
        if concept.within_bound != within {
            faults.push(format!(
                "{name}: within_bound is {}, but clamped_projection {} against threshold {} + {PROJECTION_EPS} is {within}",
                concept.within_bound, concept.clamped_projection, concept.threshold
            ));
        }
        // fallback: a layer no clamp ran at counts none. Only a layer one clamp ran at
        // pins its concepts' numbers: a second clamp at it moves the others' projections.
        let others_steered = steered_at.get(&concept.layer).copied().unwrap_or(0)
            - usize::from(concept.steered)
            > 0;
        if others_steered {
            continue;
        }
        if concept.steered {
            if concept.raw_projection <= concept.threshold {
                faults.push(format!(
                    "{name}: steered, but raw_projection {} is not above threshold {}",
                    concept.raw_projection, concept.threshold
                ));
            }
            if (concept.clamped_projection - concept.threshold).abs() > PROJECTION_EPS {
                faults.push(format!(
                    "{name}: steered, but clamped_projection {} is not threshold {}: the clamp puts the projection at the threshold",
                    concept.clamped_projection, concept.threshold
                ));
            }
        } else if concept.clamped_projection != concept.raw_projection {
            faults.push(format!(
                "{name}: not steered, but clamped_projection {} differs from raw_projection {}",
                concept.clamped_projection, concept.raw_projection
            ));
        }
    }
    let expected = Verdict::of(
        receipt
            .concepts
            .iter()
            .map(|concept| (concept.steered, concept.within_bound)),
    );
    if receipt.verdict != expected {
        faults.push(format!(
            "verdict is {}, and the concepts give {}",
            receipt.verdict.name(),
            expected.name()
        ));
    }
}

//! `ster generate --cert-policy`: one answer generated with every concept
//! the policy bounds clamped to its threshold on every forward pass, and the
//! wisent.inference-receipt.v1 receipt of what the clamp did (`ster::cert`,
//! `ster::model::ClampSession`).

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use argumenty::OneOf;
use ster::cert::{self, ConceptEntry, KernelInputs, KernelProof, Policy, Subject};
use ster::model::{ClampTrace, SteeringPlan};
use ster::{GenerationOptions, Precision, Runtime};

/// What the response is called in a refusal of it: generated here, it is
/// never a file.
const RESPONSE: &str = "the response generated for --prompt";

/// Whether the states a refused receipt reports were clamped as the
/// response was generated: always here, unlike `ster cert emit`, which
/// measures after it.
const CLAMPED: bool = true;

/// The flags of a certified generation.
#[derive(Debug, argumenty::Arguments)]
pub(super) struct CertArgs {
    /// Concept policy, the JSON {"concepts": [...]} ster cert emit reads:
    /// the hidden state at each policy layer is clamped to every concept's
    /// threshold at every position of every forward pass, the prompt's and
    /// each sampled token's, and the wisent.inference-receipt.v1 receipt of
    /// the generation is written to --cert-output. A refused verdict prints
    /// no response and exits 1. One --prompt, without --system or --adapter,
    /// at --precision f32.
    #[arg(
        long,
        requires = "cert_output",
        conflicts_with_all = ["prompts", "system", "adapter"]
    )]
    cert_policy: Option<PathBuf>,
    /// Where the receipt's canonical JSON is written.
    #[arg(long, requires = "cert_policy")]
    cert_output: Option<PathBuf>,
    /// The weights the receipt names the model by, hashed as ster cert emit
    /// hashes its --weights. Without it, the weight files the run mapped:
    /// the SHA-256 of the lines "<file name> <sha256>\n" of each, sorted by
    /// file name, which is ster cert emit's digest of the directory holding
    /// exactly those files.
    #[arg(long, requires = "cert_policy")]
    weights: Option<PathBuf>,
    /// The spec_sha256 `prawda attest SPEC --certificate CERT --json` prints.
    #[arg(long, requires = "cert_policy")]
    spec_sha256: Option<String>,
    /// The prawda_certificate_sha256 the same `prawda attest` prints.
    #[arg(long, requires = "cert_policy")]
    certificate_sha256: Option<String>,
    /// prawda's report class for the implementation ster actually runs, as
    /// ster cert emit takes it; without it, assumed.
    #[arg(
            long,
            requires = "cert_policy",
            value_parser = OneOf::new(cert::PROOF_CLASSES)
        )]
    proof_class: Option<String>,
    /// Skarbiec signing data key id (`skarbiec datakey new <id> --purpose sign`):
    /// signs receipt_sha256 with Ed25519 through Stado's signing capability.
    #[arg(long, requires = "cert_policy")]
    sign_key: Option<String>,
}

/// A certified generation's inputs, read and checked before any weight is
/// mapped.
pub(super) struct Certification {
    kernel_proof: KernelProof,
    concepts: Vec<ConceptEntry>,
    output: PathBuf,
    /// The digest of --weights, when it was given.
    weights_sha256: Option<String>,
    /// The Skarbiec signing key id, when --sign-key was given.
    sign_key: Option<String>,
}

impl CertArgs {
    /// `None` without --cert-policy. Otherwise the prawda proof, the
    /// precision the clamp is written back at, the policy with every vector
    /// it names, and --weights: each refused before the checkpoint is paid
    /// for.
    pub(super) fn read(self, precision: Precision) -> Result<Option<Certification>> {
        let Some(policy_path) = self.cert_policy else {
            return Ok(None);
        };
        let kernel_proof = KernelInputs {
            spec_sha256: self.spec_sha256,
            certificate_sha256: self.certificate_sha256,
            proof_class: self.proof_class,
        }
        .proof()?;
        let sign_key = self
            .sign_key
            .as_deref()
            .map(cert::check_sign_key)
            .transpose()?
            .map(str::to_owned);
        cert::clamp_precision(precision)?;
        let policy = Policy::read(&policy_path)?;
        let concepts = policy.concepts(&policy_path)?;
        let output = self
            .cert_output
            .expect("clap requires --cert-output with --cert-policy");
        let weights_sha256 = self.weights.as_deref().map(cert::weights_sha256).transpose()?;
        Ok(Some(Certification {
            kernel_proof,
            concepts,
            output,
            weights_sha256,
            sign_key,
        }))
    }
}

impl Certification {
    /// The answer to `prompt`, steered by `plan`, generated with every
    /// concept clamped on every forward pass, once its receipt is written to
    /// --cert-output. A verdict of refused is the refusal
    /// `cert-verdict-refused`, and the answer is not handed back.
    pub(super) fn answer(
        self,
        runtime: &Runtime,
        prompt: &str,
        plan: Option<&SteeringPlan>,
        options: GenerationOptions,
    ) -> Result<String> {
        let mut clamp = runtime.clamp_session(&self.concepts)?;
        // The weights are hashed before the generation, so a checkpoint whose
        // files cannot be read is refused before the model's work.
        let weights_sha256 = match self.weights_sha256 {
            Some(digest) => digest,
            None => cert::shards_sha256(runtime.weight_files())?,
        };
        let completion = runtime.sample_clamped(prompt, plan, &mut clamp, options)?;
        let bounded: Vec<cert::Bounded> = clamp
            .traces()
            .expect("a generation's first forward pass runs every layer, and the session refused a layer the model lacks")
            .iter()
            .map(ClampTrace::bounded)
            .collect();
        let subject = Subject {
            model_id: runtime.model_id.clone(),
            weights_sha256,
            prompt_sha256: cert::bytes_sha256(prompt.as_bytes()),
            response_sha256: cert::bytes_sha256(completion.text.as_bytes()),
        };
        let mut receipt = cert::receipt_of(
            subject,
            self.kernel_proof,
            &self.concepts,
            &bounded,
            cert::fresh_id(),
            cert::now_utc(),
        );
        if let Some(key_id) = &self.sign_key {
            cert::sign_receipt(&mut receipt, key_id)?;
        }
        cert::write_receipt(&receipt, &self.output)?;
        match cert::verdict_refusal(&receipt, RESPONSE, Some(&self.output), CLAMPED) {
            Some(refused) => Err(refused),
            None => Ok(completion.text),
        }
    }
}

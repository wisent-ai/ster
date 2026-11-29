//! `ster cert emit | verify`: the proof-carrying inference receipt of one
//! response, written and checked (`ster::cert`).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use argumenty::{Group, Arguments, Verbs, OneOf};
use ster::cert::{self, Activations, KernelInputs, Policy, Subject};
use ster::failures::file;
use ster::{ChatChoice, Precision};

use super::ModelArgs;

/// What a prompt and a response are called in a refusal of their file.
const PROMPT: &str = "the prompt";
const RESPONSE: &str = "the response";

/// Whether `ster cert emit` clamps the states it reads: never. It reads them
/// after the response was generated, so a clamp computed here never touched
/// the delivered response, and `steered_pass` would claim it had. Only a
/// generation that clamps as it decodes (`ster generate --cert-policy`) may
/// write that verdict.
const CLAMPS: bool = false;

#[derive(Debug, Verbs)]
pub(super) enum CertCommand {
    /// Measure the projection of the prompt's hidden state onto each concept
    /// vector at the policy's layers and write the wisent.inference-receipt.v1
    /// receipt: verdict pass when every concept is within its threshold,
    /// refused (exit 1; do not deliver the response) when one is above it.
    /// The signature block is left empty: no Stado capability signs through
    /// Skarbiec.
    Emit(EmitArgs),
    /// Recompute a receipt's canonical SHA-256 and check its schema, that it
    /// carries no prompt or response text, every concept's bound and the
    /// verdict; exits 1 naming each fault.
    Verify(VerifyArgs),
}

/// `ster cert emit`
#[derive(Debug, Arguments)]
#[command(group(Group::new("states").required(true).args(["activations", "from_model"])))]
pub(super) struct EmitArgs {
    // The model the receipt names; with --from-model, the one loaded.
    #[command(flatten)]
    model: ModelArgs,
    /// The model's weights, hashed into model.weights_sha256: a file is
    /// hashed as it is; a directory (a sharded checkpoint) is the SHA-256 of
    /// the lines "<file name> <sha256>\n" of every *.safetensors file in it,
    /// sorted by file name.
    #[arg(long)]
    weights: PathBuf,
    /// The prompt's text, hashed and never copied; the activations are the
    /// states the model reached reading it.
    #[arg(long)]
    prompt: PathBuf,
    /// The response's text, hashed and never copied.
    #[arg(long)]
    response: PathBuf,
    /// JSON {"concepts": [...]}, each with concept_id, layer, vector_path (a
    /// steering artifact ster vector train wrote, relative to this file) and
    /// threshold.
    #[arg(long)]
    policy: PathBuf,
    /// The file ster extract wrote for the prompt, holding the policy's
    /// layers.
    #[arg(long)]
    activations: Option<PathBuf>,
    /// Read the prompt's hidden states at the policy's layers from the
    /// model itself, as ster extract reads them, instead of --activations.
    #[arg(long)]
    from_model: bool,
    /// With --from-model: auto reads the prompt through the model's own chat
    /// template when it publishes one, off as raw text.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    chat_template: ChatChoice,
    /// With --from-model: the dtype the weights are mapped at, f32, f16 or
    /// bf16.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
    /// The spec_sha256 `prawda attest SPEC --certificate CERT --json` prints.
    #[arg(long)]
    spec_sha256: Option<String>,
    /// The prawda_certificate_sha256 the same `prawda attest` prints.
    #[arg(long)]
    certificate_sha256: Option<String>,
    /// prawda's report class for the implementation ster actually runs:
    /// verified or bounded only when prawda's build report gives that class
    /// to a module `prawda build` generated and ster ran; ster's own clamp
    /// is a hand transliteration of the spec, so tested at most when it was
    /// tested against prawda's interpreter. Without it, assumed.
    #[arg(long, value_parser = OneOf::new(cert::PROOF_CLASSES))]
    proof_class: Option<String>,
    /// Where the receipt's canonical JSON is written; the receipt is printed
    /// either way.
    #[arg(long)]
    output: Option<PathBuf>,
}

/// `ster cert verify`
#[derive(Debug, Arguments)]
pub(super) struct VerifyArgs {
    /// The receipt ster cert emit wrote.
    receipt: PathBuf,
}

pub(super) fn run(command: CertCommand) -> Result<()> {
    match command {
        CertCommand::Emit(args) => emit(args),
        CertCommand::Verify(args) => verify(args),
    }
}

fn emit(args: EmitArgs) -> Result<()> {
    // The usage refusal of an incomplete prawda proof comes before anything
    // is read, and the policy before the weights are hashed.
    let kernel_proof = KernelInputs {
        spec_sha256: args.spec_sha256,
        certificate_sha256: args.certificate_sha256,
        proof_class: args.proof_class,
    }
    .proof()?;
    let policy = Policy::read(&args.policy)?;
    let concepts = policy.concepts(&args.policy)?;
    let prompt = fs::read_to_string(&args.prompt)
        .map_err(|error| file::read::refusal(PROMPT, &args.prompt, &error))?;
    let states: BTreeMap<usize, Vec<f32>> = match &args.activations {
        Some(path) => Activations::read(path)?.states(path, &args.model.model, &args.prompt, &prompt)?,
        None => {
            let mut runtime = args.model.load_at(args.precision)?;
            runtime.set_chat_template(args.chat_template)?;
            runtime
                .activations(&prompt, &cert::layers(&concepts))?
                .into_iter()
                .collect()
        }
    };
    let widened = cert::widen(&states, &concepts)?;
    let subject = Subject {
        model_id: args.model.model.clone(),
        weights_sha256: cert::weights_sha256(&args.weights)?,
        prompt_sha256: cert::bytes_sha256(prompt.as_bytes()),
        response_sha256: cert::file_sha256(RESPONSE, &args.response)?,
    };
    let receipt = cert::receipt(
        subject,
        kernel_proof,
        &concepts,
        &widened,
        CLAMPS,
        cert::fresh_id(),
        cert::now_utc(),
    );
    if let Some(output) = &args.output {
        cert::write_receipt(&receipt, output)?;
    }
    super::answer(&receipt)?;
    let response = format!("the response in {}", args.response.display());
    match cert::verdict_refusal(&receipt, &response, args.output.as_deref(), CLAMPS) {
        Some(refused) => Err(refused),
        None => Ok(()),
    }
}

fn verify(args: VerifyArgs) -> Result<()> {
    let document = cert::read_receipt(&args.receipt)?;
    let verification = cert::verify(&document);
    super::answer(&verification)?;
    match verification.refusal(&args.receipt) {
        Some(refused) => Err(refused),
        None => Ok(()),
    }
}

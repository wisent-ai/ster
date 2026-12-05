//! `ster pairs synthesize`: a contrastive pair set written by a local model
//! or a route Stado's inference alternatives answer. Which side declined its
//! role is judged by the same generator as the pairs are written, so no
//! refusal score is asked for.

use std::num::NonZeroUsize;
use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use argumenty::{Arguments, Choice};
use dane::json;
use ster::{
    ChatChoice, DeviceChoice, GenerationOptions, Precision, Runtime,
    failures::{pairs::synthesize, refuse},
    inference::Inference,
    pairs::{self, SynthesisOptions, quality::dedupe::DedupeOptions},
};

/// Where the pair text comes from.
#[derive(Debug, Clone, Copy, Choice)]
pub(super) enum GeneratorKind {
    /// A model this machine loads.
    Local,
    /// A route Stado's inference alternatives answer (Brama among them).
    Brama,
}

#[derive(Debug, Arguments)]
pub(super) struct SynthesizeArgs {
    /// Where the pair text comes from: local or brama. Steering always
    /// needs a local model; writing pairs does not, so this route may be
    /// hosted. Neither is assumed.
    #[arg(long, value_enum)]
    generator: GeneratorKind,
    /// Route the hosted generator asks Stado's inference alternatives for: a
    /// Brama alias, a canonical provider/model route, or a selector. Wisent's
    /// own served model is wisent-backend/chat/primary. Required with
    /// --generator brama.
    #[arg(long)]
    generator_model: Option<String>,
    /// Hugging Face model id or local model directory.
    #[arg(long)]
    model: Option<String>,
    /// Immutable Hugging Face revision; defaults to main.
    #[arg(long)]
    revision: Option<String>,
    /// Runtime device: cpu, metal, cuda (the first GPU) or cuda:N (the GPU
    /// at N, counted from 0); an unknown one is a usage error. Required with
    /// --generator local.
    #[arg(long, value_parser = DeviceChoice::parse)]
    device: Option<DeviceChoice>,
    /// Dtype the local generator's base weights are mapped at: f32, f16,
    /// or bf16; required with --generator local. Ignored by --generator
    /// brama, which loads no weights. bf16 needs --device metal or cuda.
    #[arg(long, value_parser = Precision::parse)]
    precision: Option<Precision>,
    /// auto asks the local generator through the model's own chat
    /// template when it publishes one, off asks it as raw text; left out,
    /// auto. An instruct checkpoint spoken to without its markers answers
    /// with meta-instructional debris — "Step 3: Make sure your emojis are
    /// visually appealing" — rather than the pair text that was asked
    /// for. Ignored by --generator brama, which is already a chat API.
    #[arg(long, value_parser = ChatChoice::parse)]
    chat_template: Option<ChatChoice>,
    /// One-sentence description of the trait the positive side shows.
    #[arg(long = "trait")]
    trait_description: String,
    /// Number of pairs to keep after refusal and duplicate rejection; above zero.
    #[arg(long)]
    count: NonZeroUsize,
    /// Pair-set JSON the generated pairs are written to.
    #[arg(long)]
    output: PathBuf,
    /// Artifact label; unnamed, the trait description labels the set.
    #[arg(long)]
    trait_name: Option<String>,
    /// Skip the opposite-trait generation step and use this text.
    #[arg(long)]
    opposite: Option<String>,
    #[arg(long, help = concat!("Attempt budget is count times this multiplier; ", ster::own_name!(), " assumes none. Above zero; clap refuses a zero by name"))]
    retry_multiplier: NonZeroUsize,
    /// SimHash Hamming distance below which two pairs count as near-duplicates.
    #[arg(long)]
    dedupe_bits: u32,
    /// Banded-LSH band count, a divisor of 64; more bands catch more near-duplicates.
    #[arg(long)]
    dedupe_bands: u32,
    /// Token budget of one generated side.
    #[arg(long)]
    max_new_tokens: usize,
    /// Must exceed zero; argmax generation would repeat one pair.
    #[arg(long)]
    temperature: f64,
    #[arg(long)]
    top_p: f64,
    #[arg(long)]
    seed: u64,
}

pub(super) fn run(args: SynthesizeArgs) -> Result<()> {
    let options = SynthesisOptions {
        trait_description: args.trait_description,
        trait_name: args.trait_name,
        opposite: args.opposite,
        count: args.count,
        retry_multiplier: args.retry_multiplier,
        dedupe: DedupeOptions::new(args.dedupe_bits, args.dedupe_bands),
        generation: GenerationOptions {
            max_new_tokens: args.max_new_tokens,
            temperature: args.temperature,
            top_p: Some(args.top_p),
            seed: args.seed,
            shaping: ster::Shaping::NONE,
        },
    };
    // Every setting is checked before a model loads or a route is asked.
    options.validate()?;
    // The runtime or the inference writer is built inside the arm that uses
    // it: `--generator brama` must not load weights or touch a device, and
    // `--generator local` must not ask Stado.
    let (pair_set, report) = match args.generator {
        GeneratorKind::Local => {
            let given = [("--model", args.model.is_some()), ("--device", args.device.is_some()), ("--precision", args.precision.is_some())];
            if let Some(refusal) = synthesize::local_unnamed(&options.trait_description, &given) {
                return Err(refusal);
            }
            let (Some(model), Some(device), Some(precision)) = (args.model, args.device, args.precision) else {
                unreachable!("local_unnamed refused a local generator without its model, device or precision");
            };
            let mut runtime = Runtime::load_at(&model, args.revision.as_deref(), device, precision)?;
            // Synthesis is the first step of the funnel and everything
            // downstream inherits what it writes. Addressed without its
            // markers, an instruct checkpoint answers a pair request with
            // instructions about answering pair requests.
            runtime.set_chat_template(ChatChoice::or_own(args.chat_template))?;
            pairs::synthesize(pairs::Generator::Local(&runtime), &options)?
        }
        GeneratorKind::Brama => {
            let Some(route) = args.generator_model else {
                return Err(refuse(&synthesize::ROUTE_MISSING, &[("trait", &options.trait_description)]));
            };
            let writer = Inference::new(&route)?;
            pairs::synthesize(pairs::Generator::Inference(&writer), &options)?
        }
    };
    pair_set.save(&args.output)?;
    super::super::answer(&json!({
        "path": args.output.display().to_string(),
        "report": report,
    }))
}

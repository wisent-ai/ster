//! `ster vector sweep`: a prompt set answered at every strength of an
//! artifact, and every answer scored along a probe and by the unsteered
//! model's likelihood of it.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use ster::{ChatChoice, GenerationOptions, Precision, Shaping, SteeringArtifact, workflow};

use super::super::ModelArgs;

/// `ster vector sweep`
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct SweepArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// The steering artifact swept.
    #[arg(long)]
    vector: PathBuf,
    /// A prompt set ({"prompts": ["..."]}) every cell answers.
    #[arg(long)]
    prompts: PathBuf,
    #[arg(long, allow_hyphen_values = true, help = concat!("Strengths to answer at, comma-separated; 0 is the unsteered answer. ", ster::own_name!(), " assumes none"))]
    strengths: String,
    /// Layers of the artifact to sweep one at a time, comma-separated;
    /// omitted steers every layer it carries at once.
    #[arg(long, value_delimiter = ',')]
    layers: Vec<usize>,
    /// The steering artifact every answer is read along: the trait whose
    /// movement the sweep measures.
    #[arg(long)]
    probe: PathBuf,
    /// The layer the probe is read at; the probe must carry it.
    #[arg(long)]
    probe_layer: usize,
    #[arg(long)]
    max_new_tokens: usize,
    /// Zero selects deterministic argmax generation.
    #[arg(long)]
    temperature: f64,
    /// Nucleus mass; omitted samples from the whole distribution.
    #[arg(long)]
    top_p: Option<f64>,
    #[arg(long)]
    seed: u64,
    /// How many prompts are sampled together in one forward pass; 1, one
    /// after the other, when left out.
    #[arg(long)]
    batch_rows: Option<std::num::NonZeroUsize>,
    /// auto renders each prompt through the model's own chat template when
    /// it publishes one, off sends it as raw text.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    chat_template: ChatChoice,
    /// Dtype the base weights are mapped at: f32, f16, or bf16.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
}

pub(in crate::cli) fn sweep(args: SweepArgs) -> Result<()> {
    let SweepArgs {
        model,
        vector,
        prompts,
        strengths,
        layers,
        probe,
        probe_layer,
        max_new_tokens,
        temperature,
        top_p,
        seed,
        batch_rows,
        chat_template,
        precision,
    } = args;
    // The artifacts, the strengths, the layers and the prompts read no
    // model, so each is refused before the checkpoint is paid for.
    let strengths = strengths
        .split(',')
        .map(str::trim)
        .filter(|piece| !piece.is_empty())
        .map(|piece| {
            // discarded: a strength that is no number is refused, naming it
            piece.parse::<f64>().ok().filter(|strength| strength.is_finite()).ok_or_else(|| {
                ster::failures::refuse(&ster::failures::runtime::steer::STRENGTH_UNREADABLE, &[("given", piece), ("part", piece)])
            })
        })
        .collect::<Result<Vec<f64>>>()?;
    let shown = vector.display().to_string();
    let swept = SteeringArtifact::load(&vector)?;
    workflow::check_sweep(&swept, &shown, &strengths, &layers)?;
    let probe = SteeringArtifact::load(&probe)?;
    let set = workflow::PromptSet::load(&prompts)?;
    set.text_only("sweep")?;
    let mut runtime = model.load_at(precision)?;
    runtime.set_chat_template(chat_template)?;
    let encoded = set
        .prompts
        .iter()
        .map(|prompt| Ok((prompt.clone(), runtime.encode_prompt(prompt)?)))
        .collect::<Result<Vec<_>>>()?;
    let options = workflow::SweepOptions {
        vector: &swept,
        shown: &shown,
        probe: &probe,
        probe_layer,
        strengths: &strengths,
        layers: &layers,
        generation: GenerationOptions { max_new_tokens, temperature, top_p, seed, shaping: Shaping::NONE },
        // fallback: no --batch-rows answers the prompts one at a time.
        rows: batch_rows.map_or(1, std::num::NonZeroUsize::get),
    };
    let report = workflow::sweep(&runtime, &encoded, &options)?;
    super::super::answer(&report)
}

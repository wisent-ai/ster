//! `ster generate`: text from a model, steered by any number of steering
//! artifacts each at its own strength (one number or one per layer), with
//! directions written out of the residual stream, on the passes asked for,
//! when a condition on the prompt holds, or through an adapter, for one
//! prompt or a prompt set.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use ster::{
    ChatChoice, GenerationOptions, Precision, Runtime, SteeringArtifact,
    runtime::Submission,
    failures::{
        file, refuse,
        runtime::{
            encode::TEXT_BLANK,
            generate::{STRENGTHS_UNPAIRED, SYSTEM_EMPTY},
        },
    },
    model::Scope,
    runtime::{Condition, ConditionReading, Reach, Steering, StrengthSpec, parse_scope},
    tune, workflow,
};

use super::super::ModelArgs;
use super::super::input::TileArgs;
use super::certified::CertArgs;

/// What the answers file is called in a refusal of it.
const ANSWERS: &str = "the answers";

/// One prompt's answer, the condition read on its prompt when one was
/// asked, and its tokens' scores along the monitored direction when one was.
struct Answered {
    text: String,
    reading: Option<ConditionReading>,
    monitor: Option<ster::workflow::MonitorReport>,
}

pub(super) mod flags;
pub(super) mod run;

use flags::{ConditionArgs, ShapingArgs, SteeringArgs};

/// `ster generate`
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct GenerateArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// The one prompt to answer; the answer is printed.
    #[arg(long, required_unless_present = "prompts", conflicts_with = "prompts")]
    prompt: Option<String>,
    /// A prompt set ({"prompts": ["..."]}) to answer one after the other
    /// with the model loaded once; the answers are written to --output.
    #[arg(long, requires = "output")]
    prompts: Option<PathBuf>,
    /// JSON file a --prompts run writes: one {"prompt", "model_output"} per
    /// prompt, in the set's order, with the "condition" read on it when
    /// --condition is given.
    #[arg(long, requires = "prompts")]
    output: Option<PathBuf>,
    /// File whose text is the system turn the prompt is answered under. It is
    /// rendered by the model's own chat template, so it needs one: with the
    /// template absent or `--chat-template off` it is refused.
    #[arg(long)]
    system: Option<PathBuf>,
    /// Image (PNG or JPEG) to read before --prompt on a vision-language
    /// checkpoint; repeat it for several, placed in order before the
    /// prompt's text (docs/guide/models/vision.md).
    #[arg(long, requires = "prompt", conflicts_with_all = ["prompts", "system", "vector", "ablate", "ablate_everywhere", "condition", "cert_policy"])]
    image: Vec<PathBuf>,
    #[command(flatten)]
    steering: SteeringArgs,
    /// Which passes the steering applies to: all of them, only the prompt's
    /// (the states of the tokens given), or only the ones after it (the
    /// states of the tokens sampled; the first sampled token is then drawn
    /// unsteered, from the prompt's pass).
    #[arg(long, default_value = "all")]
    steer_positions: String,
    #[command(flatten)]
    condition: ConditionArgs,
    #[arg(long, help = concat!("Frozen LoRA adapter artifact to load the model with. It must have been trained for this exact model: ", ster::own_name!(), " refuses a mismatch rather than steering the wrong residual stream"))]
    adapter: Option<PathBuf>,
    /// auto renders the prompt through the model's own chat template when
    /// it publishes one, off sends the prompt as raw text. An instruct
    /// checkpoint asked a bare question continues the text instead of
    /// answering it, which is what auto exists to prevent.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    chat_template: ChatChoice,
    /// Dtype the base weights are mapped at: f32, f16, or bf16. Half
    /// precision holds a checkpoint in half the memory; a steering vector
    /// is cast to it on the way in. bf16 needs --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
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
    #[command(flatten)]
    shaping: ShapingArgs,
    /// Text that ends an answer once the answer holds it, cut from the
    /// answer as OpenAI cuts it; repeat it for several.
    #[arg(long, conflicts_with_all = ["image", "cert_policy"])]
    stop: Vec<String>,
    /// How many prompts of a --prompts set are sampled together in one
    /// forward pass through the generation engine; 1, one after the other,
    /// when left out. Each answer is the one it is alone, up to the last bit
    /// a product over several rows may round differently.
    #[arg(long, requires = "prompts")]
    batch_rows: Option<std::num::NonZeroUsize>,
    /// Steering artifact whose direction at --monitor-layer every answer
    /// token is read along, as the model read it under the run's steering;
    /// each answer is then answered with its tokens' scores.
    #[arg(long, requires = "monitor_layer", conflicts_with_all = ["image", "cert_policy"])]
    monitor: Option<PathBuf>,
    /// The layer the monitored direction is read at; the artifact must carry it.
    #[arg(long, requires = "monitor")]
    monitor_layer: Option<usize>,
    /// A JSON schema file every answer is held to: only compact JSON the
    /// schema admits is sampled, the answer ending once it is whole
    /// (docs/guide/serving/structured.md).
    #[arg(long, conflicts_with_all = ["regex", "image", "cert_policy"])]
    json_schema: Option<PathBuf>,
    /// A pattern every answer is held to, matched whole: only text the
    /// pattern can still match is sampled, the answer ending once it does.
    #[arg(long, conflicts_with_all = ["image", "cert_policy"])]
    regex: Option<String>,
    /// An intervention `ster tune reft` wrote: its learned edit moves every
    /// state at its layer, beside any steering the run names.
    #[arg(long, conflicts_with_all = ["image", "cert_policy"])]
    intervention: Option<PathBuf>,
    #[command(flatten)]
    cert: CertArgs,
    #[command(flatten)]
    tiles: TileArgs,
}

/// The system turn `--system` names, read before the weights so an
/// unreadable or empty file is refused before the checkpoint is paid for; a
/// blank --prompt beside it is refused too.
fn system_turn(system: Option<&std::path::Path>, prompt: Option<&str>) -> Result<Option<String>> {
    let Some(path) = system else {
        return Ok(None);
    };
    let shown = path.display().to_string();
    let text = std::fs::read_to_string(path)
        .map_err(|error| file::read::refusal("the system turn", path, &error))?;
    if text.trim().is_empty() {
        return Err(refuse(
            &SYSTEM_EMPTY,
            &[("path", &shown), ("bytes", &text.len().to_string())],
        ));
    }
    if let Some(prompt) = prompt.filter(|prompt| prompt.trim().is_empty()) {
        return Err(refuse(
            &TEXT_BLANK,
            &[("what", "prompt"), ("text", &format!("{prompt:?}"))],
        ));
    }
    Ok(Some(text))
}

/// The directory the answers file is written in, made before the first
/// prompt is answered.
fn answers_directory(output: &std::path::Path) -> Result<()> {
    if let Some(parent) = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        // lifetime: the directory of the answers file the operator names, kept as theirs.
        std::fs::create_dir_all(parent).map_err(|error| {
            let left = "no prompt was answered and nothing was written";
            file::write::refusal(
                "creating the directory of",
                ANSWERS,
                output,
                left,
                &error,
            )
        })?;
    }
    Ok(())
}

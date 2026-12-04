//! `ster tune decide`: calibrated decision training on labelled decisions.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use dane::json;
use ster::{ChatChoice, DecideTuneOptions, Precision, decide::ExampleSet, lora, tune};

use super::super::super::ModelArgs;
use super::super::durable::DurableArgs;
use super::super::memory::MemoryArgs;
use super::super::{note_optimizer, note_precision};

use crate::cli::input::{self, InputCheck};

/// `ster tune decide`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct DecideArgs {
    #[command(flatten)]
    #[data(flatten)]
    model: ModelArgs,
    #[arg(long, help = concat!("Labelled decisions: the same document `", ster::own_program!(), " calibrate` reads, requests with the correct answer to some of their questions"))]
    examples: PathBuf,
    /// Output LoRA adapter safetensors; the identity sidecar is written beside it.
    /// With --full, the checkpoint directory the trained weights are written to.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, required_unless_present = "full", help = concat!("Low-rank dimension shared by every adapter; ", ster::own_name!(), " assumes none"))]
    rank: Option<usize>,
    /// LoRA scaling numerator; each update is scaled by alpha over rank.
    #[arg(long, required_unless_present = "full")]
    alpha: Option<f64>,
    /// Scale each update by alpha over the square root of rank
    /// (rank-stabilized LoRA) rather than over rank.
    #[arg(long, conflicts_with = "full")]
    #[data(default)]
    rank_stabilized: bool,
    /// Train weight-decomposed adapters (DoRA): a per-output magnitude
    /// beside each low-rank update, which the adapted weight's rows are
    /// rescaled to.
    #[arg(long, conflicts_with = "full")]
    #[data(default)]
    dora: bool,
    /// Train every base weight, in f32, rather than adapters: --rank and
    /// --alpha are not taken, and the output is a checkpoint directory.
    #[arg(long, conflicts_with_all = ["rank", "alpha"])]
    #[data(default)]
    full: bool,
    /// Also train adapters on the image path of a vision-language
    /// checkpoint, at --rank and --alpha, for requests that name images:
    /// projector adapts multi_modal_projector.linear_1 and linear_2; tower
    /// adds every tower layer's q_proj, k_proj, v_proj, out_proj, mlp.fc1
    /// and mlp.fc2.
    #[arg(long, value_enum, conflicts_with = "full")]
    #[data(default)]
    train_vision: Option<lora::VisionTraining>,
    /// Comma-separated projections to adapt: query, key, value, output,
    /// gate, up, or down.
    #[arg(long, default_value = input::TARGETS)]
    #[data(default = "input::default_targets")]
    targets: String,
    /// Comma-separated layers, half-open ranges such as 8..16, or all.
    #[arg(long, default_value = input::LAYERS)]
    #[data(default = "input::default_layers")]
    layers: String,
    /// Passes over the rows.
    #[arg(long)]
    epochs: usize,
    #[arg(long)]
    learning_rate: f64,
    /// Forwards folded into one optimizer step.
    #[arg(long)]
    accumulation: usize,
    /// Steps over which the learning rate ramps up from zero.
    /// Required, including when no warmup is intended.
    #[arg(long)]
    warmup_steps: usize,
    /// Largest L2 norm one optimizer step's whole gradient keeps; a larger
    /// gradient is scaled down onto it before the step. Leave it out to step
    /// every gradient unclipped.
    #[arg(long)]
    max_grad_norm: Option<f64>,
    /// Renderings longer than this many tokens are skipped rather than
    /// truncated; a cut state is a different state.
    #[arg(long)]
    max_sequence: usize,
    /// Option orders each question is trained in. 0 is every cyclic shift,
    /// so the letter is never predictive and the model has to read the
    /// state; 1 trains on one order and lets it learn a letter.
    #[arg(long)]
    permutations: usize,
    /// auto renders every prompt through the model's own chat template
    /// when it publishes one, off sends raw text. Train in the format the
    /// decisions will be read in.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    #[data(default = "input::default_chat_template")]
    chat_template: ChatChoice,
    /// Rows folded into one forward pass.
    #[arg(long)]
    batch_size: usize,
    /// Dtype the frozen base weights are mapped at: f32, f16, or bf16.
    /// Adapters and every optimizer moment stay in f32. bf16 needs
    /// --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    #[data(default = "input::default_precision")]
    precision: Precision,
    #[arg(long)]
    seed: u64,
    #[command(flatten)]
    #[data(flatten)]
    durable: DurableArgs,
    #[command(flatten)]
    #[data(flatten)]
    memory: MemoryArgs,
}

impl InputCheck for DecideArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        self.model.check()?;
        input::required_path(&self.examples, "tune/decide examples")?;
        input::required_path(&self.output, "tune/decide output")?;
        self.memory.check()?;
        self.durable.check()
    }
}

pub(in crate::cli::tune) fn decide(args: DecideArgs) -> Result<dane::Value> {
    let DecideArgs {
        model,
        examples,
        output,
        rank,
        alpha,
        rank_stabilized,
        dora,
        full,
        train_vision,
        targets,
        layers,
        epochs,
        learning_rate,
        accumulation,
        warmup_steps,
        max_grad_norm,
        max_sequence,
        permutations,
        chat_template,
        batch_size,
        precision,
        seed,
        durable,
        memory,
    } = args;
    let device = model.device;
    let subject = "calibrated decision training";
    lora::refuse_full(full, train_vision, subject)?;
    let mut spec = super::adapter_spec(subject, full, precision, (rank, alpha, rank_stabilized, dora), (&targets, &layers), seed)?;
    spec.vision = train_vision;
    let mut options = DecideTuneOptions {
        spec,
        epochs,
        learning_rate,
        accumulation,
        batch: batch_size,
        warmup_steps,
        max_grad_norm,
        max_sequence,
        permutations,
        seed,
        durable: durable.durable(full, subject)?,
        identity: Default::default(),
    };
    // Every setting is refused before anything is read, and the examples
    // before a weight is mapped, so a bad label is refused in milliseconds.
    options.check()?;
    let example_set = ExampleSet::load(&examples)?;
    options.identity = tune::identity(
        &model.model,
        model.revision.as_deref(),
        &[("examples", examples.as_path())],
        json!(format!("{chat_template:?}")),
        json!(format!("{precision:?}")),
    )?;
    let (mut runtime, varmap, full_source) = super::trainable(
        &model.model,
        model.revision.as_deref(),
        device,
        &options.spec,
        precision,
        &options.durable,
    )?;
    memory.apply(&mut runtime)?;
    let chat = runtime.set_chat_template(chat_template)?;
    let report = tune::decide(&runtime, &varmap, &example_set, &options)?;
    let mut report = ster::json::value(&report);
    chat.annotate(&mut report)?;
    note_precision(&mut report, precision)?;
    note_optimizer(&mut report, &options.durable);
    super::finish_trained(&runtime, &varmap, full_source.as_ref(), &options.spec, report, &output, &options.durable)
}

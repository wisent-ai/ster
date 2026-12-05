//! `ster tune sft`: supervised fine-tuning from prompt and completion pairs.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use dane::json;
use ster::{ChatChoice, ExampleSet, Precision, SftOptions, tune};

use super::super::super::ModelArgs;
use super::super::durable::DurableArgs;
use super::super::memory::MemoryArgs;
use super::super::{note_optimizer, note_precision};

use crate::cli::input::{self, InputCheck};

/// `ster tune sft`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct SftArgs {
    #[command(flatten)]
    #[data(flatten)]
    pub(super) model: ModelArgs,
    /// JSON file shaped as {"examples": [{"prompt": "...", "completion": "..."}]};
    /// an example may add "system": "..." for the system turn it is served under,
    /// or be a conversation {"messages": [...], "tools": [...]} in OpenAI's shape,
    /// whose every assistant turn, reasoning and tool calls included, is a target.
    #[arg(long)]
    pub(super) examples: PathBuf,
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
    /// Across ranks, each keeps the optimizer moments of the weights it owns.
    #[arg(long, conflicts_with_all = ["rank", "alpha"])]
    #[data(default)]
    full: bool,
    /// Also train adapters on the image path of a vision-language
    /// checkpoint, at --rank and --alpha: projector adapts
    /// multi_modal_projector.linear_1 and linear_2; tower adds every tower
    /// layer's q_proj, k_proj, v_proj, out_proj, mlp.fc1 and mlp.fc2.
    #[arg(long, value_enum, conflicts_with = "full")]
    #[data(default)]
    train_vision: Option<ster::lora::VisionTraining>,
    /// Comma-separated projections to adapt: query, key, value, output,
    /// gate, up, or down. The default query,value is the pair the LoRA
    /// papers adapt first, and it is the cheapest useful choice.
    #[arg(long, default_value = input::TARGETS)]
    #[data(default = "input::default_targets")]
    targets: String,
    /// Comma-separated layers, half-open ranges such as 8..16, or all.
    #[arg(long, default_value = input::LAYERS)]
    #[data(default = "input::default_layers")]
    layers: String,
    /// Passes over the example set.
    #[arg(long)]
    epochs: usize,
    #[arg(long)]
    learning_rate: f64,
    /// Examples folded into one optimizer step.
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
    /// Examples longer than this many tokens are skipped rather than
    /// truncated; a cut completion would teach the model to stop early.
    #[arg(long)]
    max_sequence: usize,
    /// auto encodes every prompt and completion through the model's own
    /// chat template when it publishes one, off encodes raw text. An
    /// instruct checkpoint trained on raw text learns a format it will
    /// never be prompted in.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    #[data(default = "input::default_chat_template")]
    pub(super) chat_template: ChatChoice,
    /// keep makes the reasoning of a conversation's assistant turns a
    /// target like the rest of the turn; mask has the model read it without
    /// learning to write it, its <think> markers still targets.
    #[arg(long, default_value = "keep", value_parser = ster::chat::ReasoningLoss::parse)]
    #[data(default)]
    reasoning_loss: ster::chat::ReasoningLoss,
    /// Examples folded into one forward pass; --accumulation still counts
    /// forwards, so a step sees up to batch-size times accumulation examples.
    #[arg(long)]
    batch_size: usize,
    /// Lay each forward's examples end to end in rows of at most this many
    /// tokens, each attending only within itself, rather than one example a
    /// padded row; at least --max-sequence. One example a row when left out.
    #[arg(long)]
    #[data(default)]
    pack: Option<usize>,
    /// Dtype the frozen base weights are mapped at: f32, f16, or bf16.
    /// Adapters, any head, and every optimizer moment stay in f32
    /// whatever this says, because a low-rank update below the weight's
    /// own ulp rounds to nothing in half. bf16 needs --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    #[data(default = "input::default_precision")]
    pub(super) precision: Precision,
    #[arg(long)]
    pub(super) seed: u64,
    #[command(flatten)]
    #[data(flatten)]
    durable: DurableArgs,
    #[command(flatten)]
    #[data(flatten)]
    memory: MemoryArgs,
    #[command(flatten)]
    #[data(flatten)]
    held_out: HeldOutArgs,
}

/// The held-out set a run scores while it trains, how often, and which
/// weights it writes.
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(super) struct HeldOutArgs {
    /// Examples, in the shape of --examples, scored every --eval-every steps
    /// and after the last, as ster tune evaluate scores them.
    #[arg(long)]
    #[data(default)]
    eval_examples: Option<PathBuf>,
    #[arg(long, help = concat!("Optimizer steps between two scorings of the held-out set; ", ster::own_name!(), " assumes none"))]
    #[data(default)]
    eval_every: Option<std::num::NonZeroUsize>,
    /// last writes the weights the last step left; best those of the step
    /// whose held-out loss was lowest, which needs a held-out set. last when
    /// left out.
    #[arg(long)]
    #[data(default)]
    keep: Option<String>,
}

impl HeldOutArgs {
    /// The held-out examples, read, and how they are scored; none without
    /// --eval-examples.
    pub(super) fn read(&self) -> Result<Option<(ExampleSet, tune::Validation)>> {
        let validation = tune::Validation::read(("--eval-examples", self.eval_examples.is_some()), self.eval_every, self.keep.as_deref())?;
        match (validation, &self.eval_examples) {
            (Some(validation), Some(path)) => Ok(Some((ExampleSet::load(path)?, validation))),
            _ => Ok(None),
        }
    }
}

impl InputCheck for SftArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        self.model.check()?;
        input::required_path(&self.examples, "tune/sft examples")?;
        input::required_path(&self.output, "tune/sft output")?;
        self.memory.check()?;
        self.durable.check()
    }
}

impl SftArgs {
    /// The same run reading its examples from `examples` instead, which is
    /// how `ster tune distill` trains on the answers its teacher wrote.
    pub(super) fn reading(self, examples: PathBuf) -> Self {
        Self { examples, ..self }
    }
}

pub(in crate::cli::tune) fn sft(args: SftArgs) -> Result<dane::Value> {
    trained(args, None)
}

/// Supervised fine-tuning on `args`, with `note`, a field and its value,
/// folded into the report the artifact carries beside the run's own fields:
/// `ster tune distill` records there the steering the examples were
/// answered under.
pub(super) fn trained(args: SftArgs, note: Option<(&str, dane::Value)>) -> Result<dane::Value> {
    let SftArgs {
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
        chat_template,
        reasoning_loss,
        batch_size,
        pack,
        precision,
        seed,
        durable,
        memory,
        held_out,
    } = args;
    let device = model.device;
    let subject = "supervised fine-tuning";
    ster::lora::refuse_full(full, train_vision, subject)?;
    let mut spec = super::adapter_spec(subject, full, precision, (rank, alpha, rank_stabilized, dora), (&targets, &layers), seed)?;
    spec.vision = train_vision;
    let mut options = SftOptions {
        spec,
        epochs,
        learning_rate,
        accumulation,
        batch: batch_size,
        warmup_steps,
        max_grad_norm,
        max_sequence,
        seed,
        durable: durable.durable(full, subject)?,
        identity: Default::default(),
        reasoning_loss,
        validation: None,
        pack,
    };
    // Every setting is refused before the examples or a weight are read,
    // and the examples before a weight is mapped.
    options.check()?;
    options.validation = held_out.read()?;
    let example_set = ExampleSet::load(&examples)?;
    options.identity = tune::identity(
        &model.model,
        model.revision.as_deref(),
        &[("examples", examples.as_path())],
        json!(format!("{chat_template:?}")),
        json!(format!("{precision:?}")),
    )?;
    // The adapters, or every base weight with --full, have to exist before
    // the first forward pass, so the runtime is built from the spec rather
    // than patched after loading; the returned VarMap owns every trainable
    // tensor.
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
    let report = tune::sft(&runtime, &varmap, &example_set, &options)?;
    // The report is folded into the artifact so a trained adapter
    // always carries the run that produced it, and the encoding it was
    // produced in travels with it.
    let mut report = ster::json::value(&report);
    chat.annotate(&mut report)?;
    note_precision(&mut report, precision)?;
    note_optimizer(&mut report, &options.durable);
    if let (Some((field, value)), dane::Value::Object(fields)) = (note, &mut report) {
        fields.insert(field.to_owned(), value);
    }
    super::finish_trained(&runtime, &varmap, full_source.as_ref(), &options.spec, report, &output, &options.durable)
}

//! `ster tune bipo`: one steering vector learned by bi-directional preference
//! optimization over a contrastive pair set, written as a steering artifact
//! `ster generate --vector` applies.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use dane::json;
use ster::{BipoOptions, ChatChoice, DpoLoss, PairSet, Precision, Runtime, tune};

use super::super::super::{ModelArgs, resolve_pairs};
use super::super::durable::DurableArgs;
use super::super::memory::MemoryArgs;
use super::super::{note_optimizer, note_precision};

use crate::cli::input::{self, InputCheck};

/// `ster tune bipo`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct BipoArgs {
    #[command(flatten)]
    #[data(flatten)]
    model: ModelArgs,
    /// JSON file with trait_name and contrastive pairs: the positive side is
    /// what +v makes the model prefer, the negative side what -v makes it
    /// prefer. Omit it to use the active imported set.
    #[arg(long)]
    pairs: Option<PathBuf>,
    /// Output steering artifact JSON.
    #[arg(long)]
    output: PathBuf,
    /// The layer whose residual stream the vector is added to.
    #[arg(long)]
    layer: usize,
    /// The multiple of the vector added while training, in each direction.
    #[arg(long)]
    strength: f64,
    /// How hard the frozen reference pulls the policy back.
    #[arg(long)]
    beta: f64,
    /// Preference objective: dpo for the sigmoid loss, ipo for the squared
    /// error against 1/(2*beta) over length-normalized log-probabilities.
    #[arg(long, default_value = input::LOSS)]
    #[data(default = "input::default_loss")]
    loss: String,
    /// Passes over the pair set.
    #[arg(long)]
    epochs: usize,
    #[arg(long)]
    learning_rate: f64,
    /// Forwards folded into one optimizer step.
    #[arg(long)]
    accumulation: usize,
    /// Steps over which the learning rate ramps up from zero.
    #[arg(long)]
    warmup_steps: usize,
    /// Largest L2 norm one optimizer step's whole gradient keeps; a larger
    /// gradient is scaled down onto it before the step. Leave it out to step
    /// every gradient unclipped.
    #[arg(long)]
    max_grad_norm: Option<f64>,
    /// Pairs with a side longer than this many tokens are skipped rather
    /// than truncated; a cut response is not the response that was preferred.
    #[arg(long)]
    max_sequence: usize,
    /// auto encodes both sides of every pair as the assistant turn the
    /// model's own chat template renders, when it publishes one; off
    /// encodes raw text. Generate in the format the vector was learned in.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    #[data(default = "input::default_chat_template")]
    chat_template: ChatChoice,
    /// Pairs folded into one forward pass; a pair is two rows, and every
    /// pair of one forward shares that forward's direction.
    #[arg(long)]
    batch_size: usize,
    /// Dtype the frozen base weights are mapped at: f32, f16, or bf16. The
    /// vector and every optimizer moment stay in f32. bf16 needs --device metal or cuda.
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

impl InputCheck for BipoArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        self.model.check()?;
        if let Some(pairs) = &self.pairs {
            input::required_path(pairs, "tune/bipo pairs")?;
        }
        input::required_path(&self.output, "tune/bipo output")?;
        self.memory.check()?;
        self.durable.check()
    }
}

pub(in crate::cli::tune) fn bipo(args: BipoArgs) -> Result<dane::Value> {
    let BipoArgs {
        model,
        pairs,
        output,
        layer,
        strength,
        beta,
        loss,
        epochs,
        learning_rate,
        accumulation,
        warmup_steps,
        max_grad_norm,
        max_sequence,
        chat_template,
        batch_size,
        precision,
        seed,
        durable,
        memory,
    } = args;
    let mut options = BipoOptions {
        layer,
        strength,
        loss: DpoLoss::parse(&loss)?,
        beta,
        epochs,
        learning_rate,
        accumulation,
        batch: batch_size,
        warmup_steps,
        max_grad_norm,
        max_sequence,
        seed,
        // BiPO trains one steering vector; --full is not offered.
        durable: durable.durable(false, "bi-directional preference optimization")?,
        identity: Default::default(),
    };
    // Every setting but the layer, which only the model can answer, is
    // refused before the workspace, the pairs or a weight are read.
    options.check()?;
    let pairs = resolve_pairs(pairs)?;
    let pair_set = PairSet::load(&pairs)?;
    // The pair file is fingerprinted by its contents, so the active
    // imported set and the same file named with --pairs resume each other.
    options.identity = tune::identity(
        &model.model,
        model.revision.as_deref(),
        &[("pairs", pairs.as_path())],
        json!(format!("{chat_template:?}")),
        json!(format!("{precision:?}")),
    )?;
    let mut runtime = Runtime::load_at(
        &model.model,
        model.revision.as_deref(),
        model.device,
        precision,
    )?;
    memory.apply(&mut runtime)?;
    let chat = runtime.set_chat_template(chat_template)?;
    let (artifact, report) = tune::bipo(&runtime, &pair_set, &options)?;
    let mut report = ster::json::value(&report);
    chat.annotate(&mut report)?;
    note_precision(&mut report, precision)?;
    note_optimizer(&mut report, &options.durable);
    let world = &options.durable.world;
    if world.writes() {
        artifact.save(&output)?;
    }
    world.finish();
    let mut document = json!({
        "path": output.display().to_string(),
        "report": report,
    });
    super::note_world(&mut document, &options.durable);
    Ok(document)
}

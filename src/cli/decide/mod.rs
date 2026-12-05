//! The decision arms of `ster`: answering typed questions about a state, and
//! fitting the temperature that makes those answers' probabilities honest.

use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

use wisent_errors::Fallible as Result;
use ster::{
    ChatChoice, DecideOptions, Precision,
    decide::{self, Calibration, ExampleSet, RAW_TEMPERATURE, Request, Steering},
};

use super::{ModelArgs, vectors::SteeringArgs};

/// The flags every decision run shares with a calibration run.
#[derive(Debug, argumenty::Arguments)]
pub(super) struct ReadArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// auto renders every prompt through the model's own chat template when
    /// it publishes one, off sends raw text. A decision is read at the
    /// position where the assistant's answer begins, so an instruct
    /// checkpoint wants auto.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    chat_template: ChatChoice,
    /// Dtype the base weights are mapped at: f32, f16, or bf16. bf16 needs
    /// --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
    /// Option orders each question is shown in. 0 shows every option under
    /// every letter once, which cancels the model's letter preference; 1 is a
    /// single pass with no correction.
    #[arg(long, default_value_t)]
    permutations: usize,
    #[arg(long, help = concat!("A LoRA adapter trained for this exact model, such as one written by `", ster::own_program!(), " tune decide`. ", ster::own_name!(), " refuses a mismatch rather than reading the wrong model"))]
    adapter: Option<PathBuf>,
}

/// `ster decide`
#[derive(Debug, argumenty::Arguments)]
pub(super) struct DecideArgs {
    #[command(flatten)]
    read: ReadArgs,
    /// The request document: a state and its typed questions. `-` reads it
    /// from standard input.
    #[arg(long)]
    request: PathBuf,
    #[arg(long, help = concat!("A calibration written by `", ster::own_program!(), " calibrate` for this exact model"))]
    calibration: Option<PathBuf>,
    /// Also write the response document here.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Add per-order detail to the response: what the model said in each
    /// option order on its own, so a flat answer can be read for whether the
    /// content or the letter decided it.
    #[arg(long)]
    explain: bool,
    /// Read every question with these steering artifacts added to the
    /// residual stream, as `ster generate --vector --strength` adds them.
    #[command(flatten)]
    steering: SteeringArgs,
}

/// `ster calibrate`
#[derive(Debug, argumenty::Arguments)]
pub(super) struct CalibrateArgs {
    #[command(flatten)]
    read: ReadArgs,
    /// Labelled examples: requests with the correct answer to some of their
    /// questions.
    #[arg(long)]
    examples: PathBuf,
    /// Where the calibration artifact is written.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, help = concat!("Equal-width confidence bins the expected calibration error is measured over; ", ster::own_name!(), " assumes none, and the artifact records it"))]
    ece_bins: usize,
}

pub(super) fn decide(args: DecideArgs) -> Result<()> {
    let DecideArgs {
        read,
        request,
        calibration,
        output,
        explain,
        steering,
    } = args;
    // Every document is read before a single weight is mapped, so a bad
    // request, a calibration for another model or a file that is no
    // steering artifact is refused in milliseconds rather than after a full
    // checkpoint load.
    let request = load_request(&request)?;
    let calibration = calibration
        .as_deref()
        .map(|path| Calibration::load(path).map(|document| (path, document)))
        .transpose()?;
    let inputs = steering.read()?;
    let (mut runtime, mut options) = read.load()?;
    if let Some((path, document)) = &calibration {
        document.check_model(path, &runtime.model_id)?;
        options.temperature = document.temperature;
    }
    options.explain = explain;
    runtime.set_chat_template(read.chat_template)?;
    steering.warn_on_provenance(&runtime);
    let steered = Steering::new(
        &runtime,
        &inputs.paths(),
        &inputs.ablated_paths(),
        &inputs.steering(ster::model::Scope::All),
    )?;
    let response = decide::decide(
        &runtime,
        &request,
        options,
        calibration
            .as_ref()
            .map(|(path, _)| path.to_string_lossy())
            .as_deref(),
        steered.as_ref(),
    )?;
    // The answer is printed first, so a --output the disk refuses does not
    // lose a decision the model already made.
    super::answer(&response)?;
    if let Some(output) = output {
        // lifetime: --output, the operator's copy of the decision, kept until the operator removes it.
        fs::write(&output, ster::json::pretty(&response)).map_err(|error| {
            let left = "the answer is printed on standard output above; the file may be emptied or cut short";
            ster::failures::file::write::refusal("writing", "the decision", &output, left, &error)
        })?;
    }
    Ok(())
}

pub(super) fn calibrate(args: CalibrateArgs) -> Result<()> {
    let CalibrateArgs {
        read,
        examples,
        output,
        ece_bins,
    } = args;
    // The bin count is a setting: it is refused before the examples are read.
    decide::check_bins(ece_bins)?;
    let examples = ExampleSet::load(&examples)?;
    let (mut runtime, options) = read.load()?;
    runtime.set_chat_template(read.chat_template)?;
    let calibration = decide::calibrate(&runtime, &examples, options, ece_bins)?;
    calibration.save(&output)?;
    super::answer(&calibration)?;
    Ok(())
}

impl ReadArgs {
    fn load(&self) -> Result<(ster::Runtime, DecideOptions)> {
        let precision = self.precision;
        // An adapter rewrites the projections themselves, so it is attached
        // while the weights are mapped; one trained for another model is
        // refused there rather than read through.
        let runtime = match self.adapter.as_deref() {
            Some(adapter) => ster::Runtime::load_with_adapter_at(
                &self.model.model,
                self.model.revision.as_deref(),
                self.model.device,
                adapter,
                precision,
            )?,
            None => self.model.load_at(precision)?,
        };
        let options = DecideOptions {
            permutations: self.permutations,
            temperature: RAW_TEMPERATURE,
            explain: false,
        };
        Ok((runtime, options))
    }
}

fn load_request(path: &Path) -> Result<Request> {
    if path.as_os_str() != "-" {
        return Request::load(path);
    }
    let source = Path::new("/dev/stdin");
    let mut bytes = Vec::new();
    std::io::stdin().read_to_end(&mut bytes).map_err(|error| {
        ster::failures::file::read::refusal(decide::REQUEST_ROLE, source, &error)
    })?;
    Request::parse(&bytes, source)
}

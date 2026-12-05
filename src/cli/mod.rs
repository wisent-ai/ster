//! Everything the `ster` binary itself owns: the command surface a person
//! types, and the arms behind it. The library does the work; this decides
//! what was asked for and prints the answer.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use wisent_errors::Fallible as Result;
use argumenty::{Arguments, CommandLine};
use dane::ToData;
use dane::Value;
use ster::{DeviceChoice, Precision, Runtime};

mod cert;
mod command;
mod converse;
mod decide;
mod decisions;
#[path = "admin/doctor.rs"]
pub(crate) mod doctor;
#[path = "admin/errors.rs"]
mod errors;
pub(crate) mod input;
mod model;
mod onboarding;
mod pairs;
mod serve;
#[path = "admin/star.rs"]
pub(crate) mod star;
#[path = "admin/support.rs"]
pub(crate) mod support;
#[path = "admin/telemetry.rs"]
pub(crate) mod telemetry;
pub(crate) mod tune;
mod sources;
mod vectors;
mod workspace;

use command::Command;

#[derive(Debug, CommandLine)]
#[command(
    name = ster::names::PROGRAM,
    version,
    about = "Understand, measure, and control model representations",
    long_about = concat!(ster::own_name!(), " reads hidden representations from open-weight decoder models — Llama, Llama 4, Llama-Nemotron Super and Ultra, Mistral, Ministral 3, Mistral Large 3, Mixtral, Qwen2, Qwen2-MoE, Qwen3, Qwen3-MoE, Qwen3-Next, Qwen3.5, Qwen3.5-MoE, MiMo, MiMo-V2-Flash, MiMo-V2.5, Mellum, IQuest-Coder, IQuest-LoopCoder, HyperCLOVA X, Apertus, Solar Pro, Step1, openPangu-Embedded, openPangu-Ultra-MoE, Nanbeige, A.X-K1, K2-Horizon, LongCat-Flash, LongCat-Flash-Lite, Sarvam-30B, Sarvam-105B, Laguna, Muse Glimmer, PLaMo 3, HRM-Text, Inkling, Phi-2, Phi-3, PhiMoE, Granite, GraniteMoE, GraniteMoE Shared, Granite SWA, GraniteMoE SWA, Granite 4.0, StableLM, Starcoder2, Command R, Cohere2-MoE, Nemotron, Nemotron-H, Nemotron Puzzle, OLMo, OLMo 2, OLMo 3, OLMoE, FlexOlmo, OLMo Hybrid, EXAONE 3, EXAONE 4, K-EXAONE, InternLM2, InternLM3, Seed-OSS, Arcee, Arcee Trinity, Jais 2, Tele-FLM, ERNIE 4.5, ERNIE 4.5 MoE, MiniCPM, MiniCPM3, MiniMax-Text-01, MiniMax-M2, Orion, ChatGLM, GLM-4, GLM-4.5, GLM-4.7-Flash, GLM-5, GLM-5-Next, GPT-NeoX, Pythia, GPT-J, GPT-2, StarCoder, OPT, BLOOM, Falcon, Falcon-H1, MPT, DBRX, DeepSeek-MoE, DeepSeek-V2, DeepSeek-V3, DeepSeek-V3.2, DeepSeek-V4, Kimi-Linear, Kimi-K3, Step3, Step 3.5, GPT-OSS, Ling, Ling 2.5 and 3.0, Param2-MoE, Mamba, Falcon-Mamba, Mamba-2, Jamba, Bamba, Zamba2, LFM2, LFM2-MoE, HunYuan, HunYuan-MoE, HY V3, TeleChat2, TeleChat3, SmolLM3, Gemma, Gemma 2, VaultGemma, Gemma 3, Gemma 3n, Rnj-1 and Gemma 4 — trains steering directions from contrastive pairs, evaluates those directions, and applies them during generation.")
)]
struct Cli {
    /// Print every answer as `path: value` lines for a person instead of
    /// the JSON document machines read; both come from the same data.
    #[arg(long, global = true)]
    text: bool,
    #[command(subcommand)]
    command: Command,
}

/// Whether this invocation asked for text; `run` stores it before any
/// command answers, and nothing else writes it.
static TEXT: AtomicBool = AtomicBool::new(false);

/// The command this run is and when it started, set once it parsed, for the
/// telemetry `main` finishes with.
static STARTED: OnceLock<telemetry::Started> = OnceLock::new();

/// Queue what this run did, as the user agreed, once its exit status is
/// known; a run that never parsed a command reports nothing.
pub(crate) fn finish(error: Option<&wisent_errors::Fault>, status: i32) {
    if let Some(started) = STARTED.get() {
        telemetry::finish(started, error, status);
    }
}

/// The command this run is, as a refusal names it (`ster tune dpo`), once
/// it parsed; `ster` before.
pub(crate) fn shown() -> String {
    match STARTED.get() {
        Some(started) => format!("{} {}", ster::names::PROGRAM, started.command),
        None => ster::names::PROGRAM.to_owned(),
    }
}

/// Print one answer: the pretty JSON document, or with `--text` one
/// `path: value` line per leaf field, nested keys joined with dots.
pub(crate) fn answer<T: ToData>(value: &T) -> Result<()> {
    let document = ster::json::value(value);
    answer_document(&document)
}

/// Print an already constructed document without copying its JSON tree.
pub(crate) fn answer_document(value: &Value) -> Result<()> {
    if !TEXT.load(Ordering::Relaxed) {
        let pretty = ster::json::pretty(value);
        println!("{pretty}");
        return Ok(());
    }
    let mut lines = String::new();
    render(value, "", &mut lines);
    print!("{lines}");
    Ok(())
}

fn render(value: &Value, path: &str, lines: &mut String) {
    match value {
        Value::Object(fields) => {
            for (key, field) in fields {
                let child = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                render(field, &child, lines);
            }
        }
        Value::Array(items) => {
            if items.is_empty() {
                lines.push_str(&format!("{path}: []\n"));
            }
            for (index, item) in items.iter().enumerate() {
                render(item, &format!("{path}[{index}]"), lines);
            }
        }
        Value::String(text) => lines.push_str(&format!("{path}: {text}\n")),
        Value::Null => lines.push_str(&format!("{path}: -\n")),
        other => lines.push_str(&format!("{path}: {other}\n")),
    }
}

#[derive(Debug, Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct ModelArgs {
    /// Hugging Face model id or local model directory.
    #[arg(long)]
    model: String,
    /// Immutable Hugging Face revision; defaults to main.
    #[arg(long)]
    revision: Option<String>,
    /// Runtime device: cpu, metal, cuda (the first GPU) or cuda:N (the GPU
    /// at N, counted from 0); required, Ster picks none. Parsed by clap, so
    /// an unknown device is a usage error (exit 2) before anything loads.
    #[arg(long, value_parser = DeviceChoice::parse)]
    device: DeviceChoice,
}

impl ModelArgs {
    /// The shared load. Every command that maps a checkpoint goes through
    /// here, so `--precision` means the same thing on all of them and a new
    /// command cannot quietly forget it.
    fn load_at(&self, precision: Precision) -> Result<Runtime> {
        Runtime::load_at(
            &self.model,
            self.revision.as_deref(),
            self.device,
            precision,
        )
    }
}

pub(crate) fn run() -> Result<()> {
    let started = Instant::now();
    let matches = match Cli::command().try_get_matches() {
        Ok(matches) => matches,
        Err(error) => refused_by_clap(error, started),
    };
    let cli = match Cli::from_arg_matches(&matches) {
        Ok(cli) => cli,
        Err(error) => error.exit(),
    };
    let mut words = Vec::new();
    let mut current = &matches;
    while let Some((name, below)) = current.subcommand() {
        words.push(name.to_owned());
        current = below;
    }
    let command = words.join(" ");
    if telemetry::reports(&command) {
        telemetry::ask();
    }
    // discarded: `run` is called once per process, so the cell is still empty and `set` cannot refuse.
    let _ = STARTED.set(telemetry::Started {
        command,
        at: Instant::now(),
    });
    // `fn main() -> ExitCode { match cli::run() { ... } }` is the only caller.
    TEXT.store(cli.text, Ordering::Relaxed);
    // A run of a model that answered what was asked counts toward the
    // GitHub star request once it completed; a command that failed returns
    // its error before anything is counted.
    let counts = match &cli.command {
        Command::Vector { command } => {
            matches!(
                command,
                vectors::VectorCommand::Train(_) | vectors::VectorCommand::Optimize(_)
            )
        }
        Command::Generate(_) | Command::Decide(_) => true,
        Command::Tune { command } => matches!(
            command,
            tune::TuneCommand::Sft(_)
                | tune::TuneCommand::Distill(_)
                | tune::TuneCommand::Dpo(_)
                | tune::TuneCommand::Bipo(_)
                | tune::TuneCommand::Reward(_)
                | tune::TuneCommand::Grpo(_)
                | tune::TuneCommand::Decide(_)
        ),
        _ => false,
    };
    match cli.command {
        Command::Vector { command } => vectors::run(command),
        Command::Generate(args) => vectors::generate(args),
        Command::Extract(args) => vectors::extract(args),
        Command::Parity(args) => vectors::parity(args),
        Command::Cert { command } => cert::run(command),
        Command::Onboarding(args) => vectors::onboarding(args),
        Command::Decide(args) => decide::decide(args),
        Command::Calibrate(args) => decide::calibrate(args),
        Command::Decisions { command } => decisions::run(command),
        Command::Workspace { command } => workspace::run(command),
        Command::Pairs { command } => pairs::run(command),
        Command::Tune { command } => tune::run(command),
        Command::Model { command } => model::run(command),
        Command::Star { command } => star::run(command),
        Command::Errors { command } => errors::run(command),
        Command::Telemetry { command } => telemetry::run(command),
        Command::Support { command } => support::run(command),
        Command::Doctor { check: Some(check), .. } => sources::doctor(check),
        Command::Doctor { json, check: None } => doctor::run(json),
        Command::Converse(args) => converse::run(args),
        Command::Serve(args) => serve::run(args),
        Command::Sources(args) => sources::run(args),
        Command::Request { operation } => {
            let status = crate::request::run(&operation)?;
            std::process::exit(status);
        }
    }?;
    if counts {
        star::observe();
    }
    Ok(())
}

/// clap answers `--help` and a usage error (exit 2) itself and exits before
/// any command runs, so telemetry is told here: help right after a failure,
/// and the same usage error again, are frustration signals (wisent-errors
/// docs/telemetry.md). The command is named from clap's own subcommand tree,
/// never from the arguments, so no value the user typed is sent.
fn refused_by_clap(error: argumenty::Error, started: Instant) -> ! {
    use argumenty::ErrorKind;
    let command = subcommand_words(&std::env::args().skip(1 /* https://doc.rust-lang.org/std/env/fn.args.html */).collect::<Vec<_>>());
    if telemetry::reports(&command) {
        let telemetry = telemetry::telemetry();
        match error.kind() {
            ErrorKind::DisplayHelp | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand => {
                telemetry.help(&command);
            }
            ErrorKind::DisplayVersion => {}
            _ => telemetry.command(&command, error.exit_code(), started.elapsed()),
        }
    }
    error.exit()
}

/// The subcommands `arguments` name, as far as they name subcommands of
/// Ster's command tree: `workspace select x` is `workspace select`, and a
/// value or a flag ends the walk.
fn subcommand_words(arguments: &[String]) -> String {
    let mut current = Cli::command();
    let mut words = Vec::new();
    for argument in arguments {
        if argument == "help" && words.is_empty() {
            continue;
        }
        let Some(below) = current.find_subcommand(argument).cloned() else {
            break;
        };
        words.push(below.get_name().to_owned());
        current = below;
    }
    words.join(" ")
}

/// The pair-set file a command reads: the one `--pairs` names, else the
/// workspace's active set, refused by its declared cause when there is none.
fn resolve_pairs(selected: Option<PathBuf>) -> Result<PathBuf> {
    match selected {
        Some(path) => Ok(path),
        None => ster::workspace::active_pair_set(),
    }
}

//! Every top-level `ster` command and the flags it takes. The bodies live
//! beside the surfaces they drive; this is the contract a person types.

use argumenty::Verbs;

use super::converse::ConverseArgs;
use super::cert::CertCommand;
use super::decide::{CalibrateArgs, DecideArgs};
use super::decisions::DecisionsCommand;
use super::errors::ErrorsCommand;
use super::model::ModelCommand;
use super::pairs::PairsCommand;
use super::serve::ServeArgs;
use super::star::StarCommand;
use super::support::SupportCommand;
use super::telemetry::TelemetryCommand;
use super::tune::TuneCommand;
use super::vectors::{ExtractArgs, GenerateArgs, OnboardingArgs, ParityArgs, VectorCommand};
use super::workspace::WorkspaceCommand;
use super::sources::SourcesArgs;

#[derive(Debug, Verbs)]
pub(super) enum Command {
    /// Train, select, score, read, and compare steering vectors: the
    /// directions every steered run adds to the residual stream.
    Vector {
        #[command(subcommand)]
        command: VectorCommand,
    },
    /// Generate text with an optional steering artifact.
    Generate(GenerateArgs),
    /// Export hidden representations for arbitrary prompts.
    Extract(ExtractArgs),
    /// Compare this model's states after the final norm with the ones
    /// another implementation recorded for the same token ids.
    Parity(ParityArgs),
    /// Write and check proof-carrying inference receipts: a response's
    /// concept projections, clamped to their thresholds, under a canonical
    /// SHA-256.
    Cert {
        #[command(subcommand)]
        command: CertCommand,
    },
    /// Play conversations between a model and a simulated user and write
    /// each as {"messages": [...]}: the rollout tune grpo --turns trains on,
    /// with no gradient.
    Converse(ConverseArgs),
    /// Answer OpenAI-style /v1/chat/completions and /v1/completions
    /// requests over HTTP with one model, many requests sampled per pass.
    Serve(ServeArgs),
    #[command(about = concat!("List the data other tools keep that ", ster::own_name!(), " reads, one adapter each, named for its source, or say how many examples or pairs one file gives"))]
    Sources(SourcesArgs),
    /// Import existing contrastive data during first use, or replay the walkthrough.
    Onboarding(OnboardingArgs),
    /// Answer typed questions about a state from one forward pass, with a
    /// probability for every option.
    Decide(DecideArgs),
    /// Fit the temperature that makes decision probabilities honest, from
    /// labelled examples.
    Calibrate(CalibrateArgs),
    /// Get, split, and benchmark labelled decisions: the pipeline around a
    /// decision model.
    Decisions {
        #[command(subcommand)]
        command: DecisionsCommand,
    },
    #[command(about = concat!("Import and inspect ", ster::own_name!(), "'s persistent local workspace"))]
    Workspace {
        #[command(subcommand)]
        command: WorkspaceCommand,
    },
    /// Author, inspect, and synthesize contrastive pair sets.
    Pairs {
        #[command(subcommand)]
        command: PairsCommand,
    },
    /// Train, merge, score, and inspect LoRA adapters.
    Tune {
        #[command(subcommand)]
        command: TuneCommand,
    },
    /// Create and verify native local fixtures and tokenizers from explicit inputs.
    Model {
        #[command(subcommand)]
        command: ModelCommand,
    },
    /// Read, dismiss or reset the GitHub star request made once after the
    /// fifth completed run of a model.
    Star {
        #[command(subcommand)]
        command: StarCommand,
    },
    #[command(about = concat!("List, show and check every declared way a ", ster::own_name!(), " functionality fails: what failed, why, what is shown, what fixes it, its code, exit status and test"))]
    Errors {
        #[command(subcommand)]
        command: ErrorsCommand,
    },
    #[command(about = concat!("Read and change what this installation reports to ", ster::own_name!(), "'s maintainers when something fails, and send it: nothing until you answer, never your files, prompts or command arguments"))]
    Telemetry {
        #[command(subcommand)]
        command: TelemetryCommand,
    },
    #[command(about = concat!("Ask ", ster::own_name!(), "'s support for help, with ", ster::own_name!(), "'s version, this system's, this installation's id and the last failure attached, and read the replies"))]
    Support {
        #[command(subcommand)]
        command: SupportCommand,
    },
    #[command(about = concat!("Try every functionality ", ster::own_name!(), " depends on, now, on this machine, and say for each that it works, or what failed and how to fix it, or why it was not tried; exits 1 when one failed"))]
    Doctor {
        /// Print the findings as JSON.
        #[arg(long)]
        json: bool,
        /// Run one named check alone: import-sources names the model checkpoints on this
        /// machine that `--model` reads where they are.
        #[arg(long, value_enum)]
        check: Option<super::sources::DoctorCheck>,
    },
    /// Run one JSON request from a desktop app to completion: the body on
    /// stdin, NDJSON log events and one result event on stdout, and the
    /// result's status as the exit status.
    Request {
        /// The operation: vector/train, vector/optimize, vector/curve, vector/evaluate,
        /// vector/inspect, vector/compare, vector/project, vector/score, vector/ablate, generate, extract, parity, decide,
        /// calibrate, model/fixture/create, model/tokenizer/create, workspace/import, workspace/show,
        /// workspace/select, workspace/remove, pairs/import, pairs/inspect, pairs/merge,
        /// pairs/save, pairs/synthesize, errors/list, errors/show, star/status, star/dismiss,
        /// star/reset, telemetry/status, telemetry/set, telemetry/show, telemetry/flush,
        /// support/report, support/status, or
        /// tune/sft, tune/dpo, tune/reward, tune/grpo, tune/merge, tune/evaluate, tune/inspect.
        operation: String,
    },
}

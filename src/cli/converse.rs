//! `ster converse`: plays conversations between a model (optionally with an
//! adapter) and a simulated user or an environment, and writes each as
//! `{"messages": [...]}` — with the reward the environment paid each
//! assistant turn when an environment played the user.
//!
//! It is the rollout `ster tune grpo --turns` trains on, run with no gradient,
//! so the conversations an evaluation reads are produced exactly the way the
//! policy's training conversations are.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use dane::json;
use ster::failures::{amend, file, refuse, tune::rollout::TURNS_FEW};
use ster::tune::{Environment, Partner};
use ster::{ChatChoice, GenerationOptions, Precision, PromptSet, Runtime, UserSimulator, tune};

use super::ModelArgs;

#[derive(Debug, argumenty::Arguments)]
pub(super) struct ConverseArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[arg(long, help = concat!("A LoRA adapter written by ", ster::own_program!(), " tune sft or grpo, attached to --model"))]
    adapter: Option<PathBuf>,
    /// JSON file shaped as {"prompts": ["..."]}; each prompt opens one conversation.
    #[arg(long)]
    prompts: PathBuf,
    /// The model that plays the user; it answers each conversation with the
    /// roles swapped, and an empty reply ends the conversation.
    #[arg(long, required_unless_present = "environment", conflicts_with = "environment")]
    user_model: Option<String>,
    #[arg(long, help = concat!("An environment over HTTP that plays the user instead of --user-model: after every assistant turn it is posted {\"messages\": [[role, text], ...]} (with ", ster::own_environment_prefix!(), "REWARD_BEARER as the bearer when set) and answers {\"observation\": text or null, \"done\": bool, \"reward\": number}; each conversation is written with the rewards it paid"))]
    environment: Option<String>,
    /// Revision of --user-model.
    #[arg(long, requires = "user_model")]
    user_revision: Option<String>,
    /// Assistant turns per conversation, at most.
    #[arg(long)]
    turns: usize,
    /// Tokens sampled per turn, for both models.
    #[arg(long)]
    max_new_tokens: usize,
    /// A conversation plus the next turn may not exceed this many tokens.
    #[arg(long)]
    max_sequence: usize,
    #[arg(long)]
    temperature: f64,
    #[arg(long)]
    top_p: Option<f64>,
    #[arg(long)]
    seed: u64,
    /// Dtype both models are mapped at: f32, f16, or bf16.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
    /// JSONL file the conversations are written to.
    #[arg(long)]
    output: PathBuf,
}

pub(super) fn run(args: ConverseArgs) -> Result<()> {
    if let Some(user) = &args.user_model
        && args.turns <= 1
    {
        return Err(refuse(
            &TURNS_FEW,
            &[("turns", &args.turns.to_string()), ("user", user)],
        ));
    }
    let environment = args.environment.as_deref().map(Environment::parse).transpose()?;
    let prompts = PromptSet::load(&args.prompts)?;
    prompts.text_only("play conversations from")?;
    let user = args
        .user_model
        .as_deref()
        .map(|model| {
            UserSimulator::load(model, args.user_revision.as_deref(), args.model.device, args.precision)
        })
        .transpose()?;
    let partner = match (&environment, &user) {
        (Some(environment), _) => Partner::Environment(environment),
        (None, Some(user)) => Partner::User(user),
        // clap requires --user-model unless --environment is given.
        (None, None) => Partner::Alone,
    };
    let mut runtime = match &args.adapter {
        Some(adapter) => Runtime::load_with_adapter_at(
            &args.model.model,
            args.model.revision.as_deref(),
            args.model.device,
            adapter,
            args.precision,
        )?,
        None => args.model.load_at(args.precision)?,
    };
    runtime.set_chat_template(ChatChoice::Auto)?;
    let generation = GenerationOptions {
        max_new_tokens: args.max_new_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        seed: args.seed,
        shaping: ster::Shaping::NONE,
    };
    let role = concat!("the conversations ", ster::own_program!(), " converse writes");
    let shown = args.output.display().to_string();
    // As a pair set is written: the directory is made first, so an output in
    // a directory not made yet is written rather than refused as a write the
    // system broke off.
    if let Some(parent) = args.output.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        // lifetime: the directory of --output, the operator's, kept as theirs.
        std::fs::create_dir_all(parent).map_err(|error| {
            file::write::refusal("creating the directory of", role, &args.output, "no conversation was played", &error)
        })?;
    }
    // lifetime: --output, the operator's conversations, kept until the operator removes them.
    let file = File::create(&args.output).map_err(|error| {
        file::write::refusal("creating", role, &args.output, "no conversation was played", &error)
    })?;
    let mut output = BufWriter::new(file);
    let mut draw: u64 = Default::default();
    let mut turns_played: usize = Default::default();
    let total = prompts.prompts.len();
    for (index, prompt) in prompts.prompts.iter().enumerate() {
        let played = tune::rollout(
            &runtime,
            partner,
            prompt,
            args.turns,
            generation,
            args.max_sequence,
            &mut draw,
        )
        .map_err(|error| {
            amend(error, format!("it was prompt {index} of {total}; {shown} holds at most the {index} conversations played before it"))
        })?;
        turns_played += played.turns.len();
        let messages: Vec<_> = played
            .transcript
            .iter()
            .map(|(role, content)| json!({"role": role, "content": content}))
            .collect();
        let line = match partner {
            Partner::Environment(_) => {
                json!({"prompt_index": index, "messages": messages, "rewards": played.rewards})
            }
            Partner::User(_) | Partner::Alone => json!({"prompt_index": index, "messages": messages}),
        };
        writeln!(output, "{line}")
        .map_err(|error| {
            let left = format!("{shown} holds at most the {index} conversations before prompt {index}");
            file::write::refusal("writing", role, &args.output, &left, &error)
        })?;
    }
    output.flush().map_err(|error| {
        let left = format!("{shown} holds what was flushed of the {total} conversations");
        file::write::refusal("writing", role, &args.output, &left, &error)
    })?;
    super::answer(&json!({
        "output": args.output.display().to_string(),
        "conversations": prompts.prompts.len(),
        "assistant_turns": turns_played,
        "user_model": args.user_model,
        "environment": environment.as_ref().map(Environment::url),
        "adapter": args.adapter.as_ref().map(|path| path.display().to_string()),
    }))?;
    Ok(())
}

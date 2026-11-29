//! `ster serve`: one model, with its adapter when one is named, answering
//! OpenAI-style `/v1/chat/completions`, `/v1/completions` and
//! `/v1/embeddings` requests and distributed RL's `/v1/ster/sample`,
//! `/v1/ster/score` and `/v1/ster/weights` over HTTP through the generation
//! engine (src/serve), every completion steered by the server's default
//! steering unless it names its own.

use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};

use wisent_errors::Fallible as Result;
use ster::failures::{
    refuse,
    runtime::serve::{LISTEN_UNBOUND, LORA_NAME_TAKEN, LORA_UNREADABLE},
};
use ster::runtime::{PoolSettings, check_engine, parse_scope};
use ster::serve::{Defaults, Guard, Replacement, ServeOptions};
use ster::{ChatChoice, Precision, Runtime, workflow};

use super::ModelArgs;
use super::input::TileArgs;
use super::vectors::SteeringArgs;

#[derive(Debug, argumenty::Arguments)]
pub(super) struct ServeArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[arg(long, help = concat!("A LoRA adapter written by ", ster::own_program!(), " tune sft or grpo, attached to --model"))]
    adapter: Option<PathBuf>,
    /// The address to listen at: an address of this machine and a free port.
    #[arg(long)]
    listen: SocketAddr,
    /// Requests sampled in one forward pass; a request sent while others
    /// sample joins them as soon as a row is free.
    #[arg(long)]
    batch_rows: usize,
    /// Token slots in one block of the key-value pool.
    #[arg(long)]
    kv_block_tokens: usize,
    /// Blocks in the key-value pool. A request waits for blocks rather
    /// than outgrowing it; one that could never fit is refused.
    #[arg(long)]
    kv_blocks: usize,
    /// Tokens sampled for a request that gives no max_tokens.
    #[arg(long)]
    max_new_tokens: usize,
    /// Temperature of a request that gives none; 0 takes the most likely
    /// token at every step.
    #[arg(long)]
    temperature: f64,
    /// Nucleus of a request that gives no top_p; leave it out to sample
    /// from the whole distribution.
    #[arg(long)]
    top_p: Option<f64>,
    /// The first seed of a request that gives none; every choice drawn
    /// without one takes the next.
    #[arg(long)]
    seed: u64,
    /// auto renders chat requests through the model's chat template; off
    /// refuses them, and text requests are encoded as raw text either way.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    chat_template: ChatChoice,
    /// Dtype the weights are mapped at: f32, f16, or bf16.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
    /// The largest request body read, in bytes; a larger one is refused
    /// with HTTP 413 before it is read.
    #[arg(long)]
    max_body_bytes: usize,
    /// The environment variable holding the bearer a request to
    /// /v1/ster/weights must send as `Authorization: Bearer`; without it
    /// every weights request is refused with HTTP 403.
    #[arg(long)]
    weights_token_env: Option<String>,
    #[command(flatten)]
    tiles: TileArgs,
    /// The steering every completion that names none of its own is sampled
    /// under; a request's `steering` object replaces it for that request.
    #[command(flatten)]
    steering: SteeringArgs,
    /// Which passes the default steering applies to: all, prompt or
    /// generated.
    #[arg(long, default_value = "all")]
    steer_positions: String,
    /// A LoRA adapter served beside the model as name=path: a request whose
    /// `model` is the name is sampled under it, any other on the model as
    /// loaded; repeat it for several, each a model of its own in /v1/models.
    #[arg(long)]
    lora: Vec<String>,
}

/// The served adapters `given` names, as name=path, refused when one is not
/// a name and a path or a name is given twice or is the served model's id
/// `model`.
fn served_adapters(given: &[String], model: &str) -> Result<Vec<(String, PathBuf)>> {
    let mut served: Vec<(String, PathBuf)> = Vec::with_capacity(given.len());
    for entry in given {
        let refused = |why: &str| refuse(&LORA_UNREADABLE, &[("given", entry), ("why", why)]);
        let (name, path) = entry.split_once('=').ok_or_else(|| refused("names no adapter after an ="))?;
        if name.is_empty() {
            return Err(refused("names no model before its ="));
        }
        if path.is_empty() {
            return Err(refused("names no adapter after its ="));
        }
        let taken = if name == model {
            Some("the served model".to_owned())
        } else {
            served.iter().find(|(other, _)| other == name).map(|(_, other)| format!("the adapter {}", other.display()))
        };
        if let Some(taken) = taken {
            return Err(refuse(&LORA_NAME_TAKEN, &[("name", name), ("path", path), ("taken", &taken), ("model", model)]));
        }
        served.push((name.to_owned(), PathBuf::from(path)));
    }
    Ok(served)
}

pub(super) fn run(args: ServeArgs) -> Result<()> {
    let pool = PoolSettings {
        block_tokens: args.kv_block_tokens,
        blocks: args.kv_blocks,
    };
    check_engine("--batch-rows", args.batch_rows, pool)?;
    // Read before the model loads, so a bearer left unset, a steering
    // document that cannot be read or a strength that does not read costs
    // no load.
    let guard = args.weights_token_env.as_deref().map(Guard::from_env).transpose()?;
    let steering = args.steering.read()?;
    let defaults = Defaults {
        vectors: steering.vectors.into_iter().map(|(_, artifact)| artifact).zip(steering.strengths).collect(),
        ablated: steering.ablated.into_iter().map(|(_, artifact, reach)| (artifact, reach)).collect(),
        scope: parse_scope(&args.steer_positions)?,
        adapters: served_adapters(&args.lora, &args.model.model)?,
    };
    let runtime = load(&args, &args.model.model, args.model.revision.as_deref(), args.adapter.as_deref())?;
    args.steering.warn_on_provenance(&runtime);
    let listener = TcpListener::bind(args.listen).map_err(|error| {
        refuse(
            &LISTEN_UNBOUND,
            &[("address", &args.listen.to_string()), ("error", &error.to_string())],
        )
    })?;
    workflow::progress(format!(
        "serving {} at http://{}/v1 ({} rows per pass, {} blocks of {} tokens)",
        runtime.model_id, args.listen, args.batch_rows, args.kv_blocks, args.kv_block_tokens
    ));
    let options = ServeOptions {
        rows: args.batch_rows,
        pool,
        max_new_tokens: args.max_new_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        seed: args.seed,
        max_body_bytes: args.max_body_bytes,
    };
    // A replacement that names a model is read at that model's default
    // revision: --revision names the served model's.
    let loader = |replacement: &Replacement| match &replacement.model {
        Some(model) => load(&args, model, None, replacement.adapter.as_deref()),
        None => load(&args, &args.model.model, args.model.revision.as_deref(), replacement.adapter.as_deref()),
    };
    ster::serve::run(runtime, listener, &options, guard, &loader, &defaults)
}

/// `model` at `revision`, with `adapter` attached when one is named,
/// loaded with every other setting of `args`: the weights the server
/// starts with, and every replacement a weights request names.
fn load(args: &ServeArgs, model: &str, revision: Option<&str>, adapter: Option<&Path>) -> Result<Runtime> {
    let mut runtime = match adapter {
        Some(adapter) => Runtime::load_with_adapter_at(model, revision, args.model.device, adapter, args.precision)?,
        None => Runtime::load_at(model, revision, args.model.device, args.precision)?,
    };
    // Every prompt pass and every step attend in the asked tiles.
    runtime.set_memory(ster::model::Memory {
        tiles: args.tiles.tiles(),
        ..Default::default()
    })?;
    runtime.set_chat_template(args.chat_template)?;
    Ok(runtime)
}

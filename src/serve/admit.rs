//! A request turned into the engine's submissions: its prompt encoded, its
//! images read and placed, the plan it is steered by — its own or the
//! server's, and none when its condition does not hold — and one
//! submission per choice, each seeded.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use wisent_errors::Fallible as Result;
use base64::Engine as _;
use candle_core::Tensor;
use dane::{Value, json};

use crate::artifact::SteeringArtifact;
use crate::chat::{self, Parsed, structured};
use crate::model::{Images, SteeringPlan};
use crate::runtime::{Condition, Engine, GenerationOptions, Reach, Runtime, Steering, Submission, Ticket};

use super::ServeOptions;
use super::openai::{Call, Prompt, SteeringCall, Turn, unsupported_refusal};

/// The prefix of an image sent inline, as OpenAI's clients send one.
const DATA_URL: &str = "data:";
/// The marker between a data URL's media type and its base64 bytes.
const BASE64_MARK: &str = ";base64,";
/// The prefix of an image named by its local path as a URL.
const FILE_URL: &str = "file://";

/// A request entered: its prompt's length, a ticket per choice, what its
/// answer says of the steering it was sampled under, and what its answer
/// tokens are monitored along.
pub(super) struct Entered {
    pub(super) prompt_tokens: usize,
    pub(super) tickets: Vec<Ticket>,
    pub(super) steering: Option<Value>,
    pub(super) monitor: Option<Monitored>,
}

/// A request's monitor: the artifact, its layer, and the plan and served
/// adapter set the request's choices were sampled under, which the monitor
/// reads them under again.
pub(super) struct Monitored {
    pub(super) artifact: SteeringArtifact,
    pub(super) layer: usize,
    pub(super) plan: Option<Arc<SteeringPlan>>,
    pub(super) adapter: Option<Arc<crate::lora::Adapters>>,
}

/// The monitor `call` asks for, read and checked against `runtime` before
/// any choice is sampled: an artifact for another model, or one that
/// carries no direction at the layer, is refused now rather than after.
fn monitored(
    runtime: &Runtime,
    call: &Call,
    plan: Option<&Arc<SteeringPlan>>,
    adapter: Option<&Arc<crate::lora::Adapters>>,
) -> Result<Option<Monitored>> {
    let Some((path, layer)) = &call.monitor else {
        return Ok(None);
    };
    let artifact = SteeringArtifact::load(Path::new(path))?;
    runtime.check_steering(&artifact)?;
    if !artifact.vectors.iter().any(|vector| vector.layer == *layer) {
        let carried: Vec<String> = artifact.vectors.iter().map(|vector| vector.layer.to_string()).collect();
        return Err(crate::failures::refuse(
            &crate::failures::workflow::project::LAYER_UNCARRIED,
            &[("trait", &artifact.trait_name), ("layer", &layer.to_string()), ("carried", &carried.join(", "))],
        ));
    }
    Ok(Some(Monitored { artifact, layer: *layer, plan: plan.cloned(), adapter: adapter.cloned() }))
}

/// The prompt's tokens and a ticket per choice, every choice of the
/// request reading the same image features under the same plan and
/// adapter set, so they share one prompt pass. The plan is the request's
/// own `steering` when it names one and the server's `defaults` otherwise;
/// the adapter set is the served one its `model` names, or none — the
/// model as loaded — for any other model.
pub(super) fn submitted(
    runtime: &Runtime,
    engine: &mut Engine<'_>,
    call: &Call,
    options: &ServeOptions,
    (defaults, served): (Option<&Arc<SteeringPlan>>, &super::Served),
    request: usize,
    drawn: &mut u64,
) -> Result<Entered> {
    let (tokens, images) = match &call.prompt {
        Prompt::Chat(turns) => chat(runtime, call, turns, request)?,
        Prompt::Text(text) => (runtime.encode(text)?, None),
    };
    let (plan, steering) = match &call.steering {
        Some(own) => planned(runtime, own, &tokens)?,
        None => (defaults.cloned(), defaults.map(|_| json!({"source": "server", "applied": true}))),
    };
    // Checked before any choice is submitted, so a refused monitor leaves
    // nothing in the engine.
    let adapter = call.model.as_deref().and_then(|name| served.get(name)).cloned();
    let monitor = monitored(runtime, call, plan.as_ref(), adapter.as_ref())?;
    // One grammar for every choice, so the masks one choice computes serve
    // the others.
    let grammar = call.grammar.clone().map(|pattern| runtime.grammar(pattern));
    // fallback: a request that names no max_tokens is given the server's --max-new-tokens.
    let budget = call.max_tokens.unwrap_or(options.max_new_tokens);
    // fallback: one completion unless the request asks for `n`, as OpenAI answers.
    let choices = call.choices.unwrap_or(1);
    let mut tickets = Vec::with_capacity(choices);
    for choice in 0..choices as u64 {
        let generation = GenerationOptions {
            max_new_tokens: budget,
            // fallback: a request that names no temperature is given the server's.
            temperature: call.temperature.unwrap_or(options.temperature),
            top_p: call.top_p.or(options.top_p),
            seed: seed(call.seed, choice, options, drawn),
            shaping: call.shaping,
        };
        tickets.push(engine.submit(Submission {
            tokens: tokens.clone(),
            options: generation,
            stops: call.stops.clone(),
            images: images.clone(),
            steering: plan.clone(),
            top_logprobs: call.logprobs,
            bias: call.bias.clone(),
            grammar: grammar.clone(),
            adapter: adapter.clone(),
        })?);
    }
    Ok(Entered {
        prompt_tokens: tokens.len(),
        tickets,
        steering,
        monitor,
    })
}

/// The plan a request's own `steering` makes on `runtime` for the prompt
/// `tokens`, and what its answer says of it: `None` when it adds and
/// writes out nothing, or when its condition does not hold on the prompt.
/// Every artifact is read from its path here and passes the checks `ster
/// generate` makes.
fn planned(runtime: &Runtime, own: &SteeringCall, tokens: &[u32]) -> Result<(Option<Arc<SteeringPlan>>, Option<Value>)> {
    let load = |path: &str| SteeringArtifact::load(Path::new(path));
    let added = own
        .vectors
        .iter()
        .map(|(path, strength)| Ok((load(path.as_str())?, strength.clone())))
        .collect::<Result<Vec<_>>>()?;
    let ablated = own
        .ablate
        .iter()
        .map(|path| (path, Reach::Layers))
        .chain(own.ablate_everywhere.iter().map(|path| (path, Reach::Everywhere)))
        .map(|(path, reach)| Ok((load(path.as_str())?, reach)))
        .collect::<Result<Vec<_>>>()?;
    let plan = runtime.steering_plan_composed(&Steering {
        parts: added.iter().map(|(artifact, strength)| (artifact, strength.clone())).collect(),
        ablations: ablated.iter().map(|(artifact, reach)| (artifact, *reach)).collect(),
        scope: own.scope,
    })?;
    let reading = match &own.condition {
        Some(condition) => {
            let artifact = load(condition.vector.as_str())?;
            Some(runtime.condition_reading(
                tokens,
                &Condition {
                    artifact: &artifact,
                    layer: condition.layer,
                    threshold: condition.threshold,
                    below: condition.below,
                },
            )?)
        }
        None => None,
    };
    let holds = reading.as_ref().is_none_or(|reading| reading.holds);
    let plan = plan.filter(|_| holds).map(Arc::new);
    let mut said = json!({
        "source": "request",
        "applied": plan.is_some(),
        "steer_positions": own.scope.name(),
    });
    if let Some(reading) = reading {
        said["condition"] = json!({
            "layer": reading.layer,
            "similarity": reading.similarity,
            "threshold": reading.threshold,
            "below": reading.below,
            "holds": reading.holds,
        });
    }
    Ok((plan, Some(said)))
}

/// The seed of choice `choice` of a request: its own `seed` advanced by
/// the choice, or without one the server's `--seed` advanced by every
/// choice drawn without one so far, `drawn`, which it counts.
pub(super) fn seed(given: Option<u64>, choice: u64, options: &ServeOptions, drawn: &mut u64) -> u64 {
    match given {
        Some(seed) => seed.wrapping_add(choice),
        None => {
            let seed = options.seed.wrapping_add(*drawn);
            *drawn = drawn.wrapping_add(1);
            seed
        }
    }
}

/// A conversation through the chat template — each assistant turn's
/// reasoning and tool calls, `tool` turns and the request's tools with it
/// — its images' tokens placed before it and their features read, in the
/// order the turns show them. An assistant turn sent as text in the chat
/// format's markup is read into its parts first.
fn chat(runtime: &Runtime, call: &Call, turns: &[Turn], request: usize) -> Result<(Vec<u32>, Option<Images>)> {
    if let Some(tools) = &call.tools
        && !runtime.template_reads_tools()
    {
        return Err(unsupported_refusal(call.route, "tools", "tool calls from a model whose chat template reads no tools", tools));
    }
    let parsed: Vec<Option<Parsed>> = turns
        .iter()
        .map(|turn| {
            let plain = turn.role == "assistant" && turn.reasoning.is_none() && turn.calls.is_empty();
            plain.then(|| structured(&turn.content)).flatten()
        })
        .collect();
    let read: Vec<chat::Turn<'_>> = turns
        .iter()
        .zip(&parsed)
        .map(|(turn, parsed)| match parsed {
            Some(parsed) => chat::Turn {
                role: &turn.role,
                content: &parsed.content,
                reasoning: parsed.reasoning.as_deref(),
                tool_calls: &parsed.tool_calls,
            },
            None => chat::Turn {
                role: &turn.role,
                content: &turn.content,
                reasoning: turn.reasoning.as_deref(),
                tool_calls: &turn.calls,
            },
        })
        .collect();
    let tokens = runtime.encode_turns(&read, call.tools.as_ref())?;
    let addresses: Vec<&String> = turns.iter().flat_map(|turn| &turn.images).collect();
    if addresses.is_empty() {
        return Ok((tokens, None));
    }
    let mut pixels = Vec::with_capacity(addresses.len());
    for (index, address) in addresses.iter().enumerate() {
        pixels.push(read_image(runtime, call, address, request, index)?);
    }
    let (tokens, _) = runtime.place_images(tokens, pixels.len())?;
    let held: Vec<&Tensor> = pixels.iter().collect();
    Ok((tokens, Some(runtime.image_features(&held)?)))
}

/// The image at `address`, preprocessed: a `data:` URL's bytes or a local
/// path. A model without a vision tower refuses it here, as `ster
/// generate --image` does; an address on the network is refused, since
/// this server fetches nothing.
fn read_image(runtime: &Runtime, call: &Call, address: &str, request: usize, index: usize) -> Result<Tensor> {
    let path = if let Some(inline) = address.strip_prefix(DATA_URL) {
        let Some((_, encoded)) = inline.split_once(BASE64_MARK) else {
            return Err(unsupported_refusal(call.route, "image_url", "an inline image not encoded as base64", &Value::from(address)));
        };
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|error| unsupported_refusal(call.route, "image_url", &format!("an inline image whose base64 does not decode ({error})"), &Value::from("data:…")))?;
        // The preprocessor reads a file, so the bytes are written to one of
        // this request's own and read back; the format is told from them.
        let path = std::env::temp_dir().join(format!("{}-serve-{}-{request}-{index}", crate::own_id!(), std::process::id()));
        // lifetime: this request's own scratch copy of its inline image, removed once the preprocessor has read it.
        std::fs::write(&path, &bytes).map_err(|error| {
            crate::failures::file::write::refusal("writing", "an inline image this request sent", &path, "the request was not answered", &error)
        })?;
        let read = runtime.image_pixels(std::slice::from_ref(&path));
        // discarded: the file is this request's scratch; one left behind
        // in the temporary directory changes no answer.
        let _ = std::fs::remove_file(&path);
        return Ok(read?.remove(0));
    } else if address.starts_with("http://") || address.starts_with("https://") {
        return Err(unsupported_refusal(call.route, "image_url", "an image fetched from the network", &Value::from(address)));
    } else {
        // fallback: an address that is no file:// URL is read as a path.
        PathBuf::from(address.strip_prefix(FILE_URL).unwrap_or(address))
    };
    Ok(runtime.image_pixels(std::slice::from_ref(&path))?.remove(0))
}

//! The generate job: every document read before the weights, then one
//! answer sampled through the engine `ster generate` samples through.

use super::*;

pub(in crate::request) fn generate_job(request: GenerateRequest) -> Result<Value> {
    use ster::runtime::{Condition, Reach, Steering, Submission, check_shaping, parse_scope};
    // The sampler's settings read no model and are refused first.
    let shaping = ster::Shaping {
        top_k: request.top_k,
        min_p: request.min_p,
        repetition_penalty: request.repetition_penalty,
        // fallback: an absent frequency or presence penalty is zero, which lowers nothing.
        frequency_penalty: request.frequency_penalty.unwrap_or_default(),
        presence_penalty: request.presence_penalty.unwrap_or_default(),
    };
    check_shaping(&shaping)?;
    // Every document is read before a single weight is mapped, so the
    // wrong-document refusal costs no checkpoint load, and every strength,
    // the scope and the condition's settings are read before them.
    let strengths = request
        .steering
        .iter()
        .map(|part| part.strength())
        .collect::<Result<Vec<_>>>()?;
    // fallback: no steer positions steers every position
    let scope = parse_scope(request.steer_positions.as_deref().unwrap_or("all"))?;
    let artifacts = request
        .steering
        .iter()
        .map(|part| SteeringArtifact::load(Path::new(&part.vector)))
        .collect::<Result<Vec<_>>>()?;
    let ablated = request
        .ablate
        .iter()
        .map(|path| (path, Reach::Layers))
        .chain(request.ablate_everywhere.iter().map(|path| (path, Reach::Everywhere)))
        .map(|(path, reach)| Ok((SteeringArtifact::load(Path::new(path))?, reach)))
        .collect::<Result<Vec<_>>>()?;
    let monitored = request
        .monitor
        .as_ref()
        .map(|part| Ok::<_, wisent_errors::Fault>((SteeringArtifact::load(Path::new(&part.vector))?, part.layer)))
        .transpose()?;
    // The grammar is compiled before the weights, as `ster generate` does.
    let shape = match (&request.json_schema, &request.regex) {
        (Some(_), Some(regex)) => {
            return Err(ster::failures::refuse(
                &ster::failures::runtime::grammar::SCHEMA_UNSUPPORTED,
                &[
                    ("keyword", "regex"),
                    ("path", "#"),
                    ("why", "stands beside jsonSchema, and an answer is held to one grammar"),
                    ("value", regex),
                ],
            ));
        }
        (Some(path), None) => {
            let path = Path::new(path);
            let bytes = std::fs::read(path).map_err(|error| ster::failures::file::read::refusal("the JSON schema", path, &error))?;
            let schema: dane::Value = dane::from_slice(&bytes)
                .map_err(|error| ster::failures::file::json::refusal("the JSON schema", "a JSON schema object", path, &error))?;
            Some(ster::runtime::Shape::Schema(schema))
        }
        (None, Some(regex)) => Some(ster::runtime::Shape::Pattern(regex.clone())),
        (None, None) => None,
    };
    let pattern = shape.as_ref().map(ster::runtime::Shape::compile).transpose()?;
    let condition_artifact = request
        .condition
        .as_ref()
        .map(|part| SteeringArtifact::load(Path::new(&part.vector)))
        .transpose()?;
    let condition = request
        .condition
        .as_ref()
        .zip(condition_artifact.as_ref())
        .map(|(part, artifact)| Condition {
            artifact,
            layer: part.layer,
            threshold: part.threshold,
            below: part.below,
        });
    if let Some(condition) = &condition {
        condition.check()?;
    }
    // An adapter rewrites the projections themselves, so it is attached while
    // the weights are mapped rather than applied per token the way a steering
    // vector is.
    let mut runtime = match request
        .adapter
        .as_deref()
        .filter(|value| !value.trim().is_empty())
    {
        Some(adapter) => Runtime::load_with_adapter_at(
            &request.model.model,
            request.model.revision.as_deref(),
            request.model.device,
            Path::new(adapter),
            request.precision,
        )?,
        None => request.model.load_runtime_at(request.precision)?,
    };
    runtime.set_chat_template(ster::ChatChoice::or_own(request.chat_template))?;
    let named = request
        .steering
        .iter()
        .map(|part| part.vector.as_str())
        .chain(request.ablate.iter().map(String::as_str))
        .chain(request.ablate_everywhere.iter().map(String::as_str));
    for path in named {
        tune_lib::warn_on_provenance(Path::new(path), "direction", &runtime);
    }
    if let Some((artifact, layer)) = &monitored {
        workflow::check_direction(&runtime, artifact, *layer)?;
    }
    let grammar = pattern.map(|pattern| runtime.grammar(pattern));
    let plan = runtime
        .steering_plan_composed(&Steering {
            parts: artifacts.iter().zip(strengths).collect(),
            ablations: ablated.iter().map(|(artifact, reach)| (artifact, *reach)).collect(),
            scope,
        })?
        .map(std::sync::Arc::new);
    let tokens = runtime.encode_prompt(&request.prompt)?;
    let reading = condition
        .as_ref()
        .map(|condition| runtime.condition_reading(&tokens, condition))
        .transpose()?;
    let steered = reading.as_ref().is_none_or(|reading| reading.holds);
    // The engine is the path `ster generate` samples through, so the request
    // ends at a stop text as the command does.
    let submission = Submission {
        stops: request.stop.clone(),
        steering: plan.clone().filter(|_| steered),
        grammar,
        ..Submission::new(
            tokens,
            GenerationOptions {
                max_new_tokens: request.max_new_tokens,
                temperature: request.temperature,
                top_p: request.top_p,
                seed: request.seed,
                shaping,
            },
        )
    };
    let generated = runtime.sample_batch(vec![submission], 1, None)?.remove(0);
    let mut answer = json!({"text": generated.text});
    if let Some(reading) = reading {
        answer["condition"] = json!({
            "layer": reading.layer,
            "similarity": reading.similarity,
            "threshold": reading.threshold,
            "below": reading.below,
            "holds": reading.holds,
        });
    }
    if let Some((artifact, layer)) = &monitored {
        let report = workflow::monitor(
            &runtime,
            artifact,
            *layer,
            (&generated.prompt, &generated.tokens),
            plan.as_deref().filter(|_| steered),
        )?;
        answer["monitor"] = ster::json::value(&report);
    }
    Ok(answer)
}

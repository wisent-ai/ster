//! `ster generate` run: every document read before the weights, then each
//! prompt answered under the plan its condition leaves it.

use super::*;
use super::flags::reading_json;

pub(in crate::cli) fn generate(args: GenerateArgs) -> Result<()> {
    let GenerateArgs {
        model,
        prompt,
        prompts,
        output,
        system,
        image,
        steering,
        steer_positions,
        condition,
        adapter,
        chat_template,
        precision,
        max_new_tokens,
        temperature,
        top_p,
        seed,
        shaping,
        stop,
        batch_rows,
        monitor,
        monitor_layer,
        json_schema,
        regex,
        intervention,
        cert,
        tiles,
    } = args;
    // The sampler's settings read no model, so a wrong one is refused
    // before anything is read.
    let shaping = shaping.shaping();
    ster::runtime::check_shaping(&shaping)?;
    // The monitored artifact is read before the weights, as every steering
    // document is.
    let monitored = monitor
        .as_deref()
        .map(|path| Ok::<_, wisent_errors::Fault>((SteeringArtifact::load(path)?, monitor_layer.expect("clap requires --monitor-layer with --monitor"))))
        .transpose()?;
    // The grammar is compiled before the weights: a pattern or a schema it
    // cannot hold an answer to is refused before the checkpoint is paid for.
    let shape = match (&json_schema, &regex) {
        (Some(path), _) => {
            let bytes = std::fs::read(path).map_err(|error| file::read::refusal("the JSON schema", path, &error))?;
            let schema: dane::Value = dane::from_slice(&bytes)
                .map_err(|error| file::json::refusal("the JSON schema", "a JSON schema object", path, &error))?;
            Some(ster::runtime::Shape::Schema(schema))
        }
        (None, Some(pattern)) => Some(ster::runtime::Shape::Pattern(pattern.clone())),
        (None, None) => None,
    };
    let pattern = shape.as_ref().map(ster::runtime::Shape::compile).transpose()?;
    let intervention = intervention
        .as_deref()
        .map(|path| Ok::<_, wisent_errors::Fault>((path.to_path_buf(), ster::artifact::Intervention::load(path)?)))
        .transpose()?;
    // Every document is read before a single weight is mapped, so the
    // wrong-document refusal costs no checkpoint load; how the flags pair
    // up and whether every strength and the scope read is checked first.
    let inputs = steering.read()?;
    let scope = parse_scope(&steer_positions)?;
    let condition = condition.read()?;
    // The system turn is read here for the same reason: an unreadable or
    // empty file is refused before the checkpoint is paid for.
    let system = system_turn(system.as_deref(), prompt.as_deref())?;
    // A prompt set is read before the weights too, so a malformed or empty
    // set is refused before the checkpoint is paid for.
    let prompt_set = prompts.as_deref().map(ster::PromptSet::load).transpose()?;
    // A set's images would need `--image`'s path per prompt; it is refused
    // rather than read as text.
    if let Some(set) = &prompt_set {
        set.text_only("answer with --prompts")?;
    }
    // A certified generation's prawda proof, policy, vectors and --weights
    // are read here too, and a precision the clamp cannot be written back
    // at is refused, all before the checkpoint is paid for.
    let certification = cert.read(precision)?;
    // An adapter rewrites the projections themselves, so it is
    // attached while the weights are mapped rather than applied per
    // token the way a steering vector is.
    let mut runtime = match adapter.as_deref() {
        Some(adapter) => Runtime::load_with_adapter_at(
            &model.model,
            model.revision.as_deref(),
            model.device,
            adapter,
            precision,
        )?,
        None => model.load_at(precision)?,
    };
    // The prompt pass and every step after it attend in the asked tiles.
    runtime.set_memory(ster::model::Memory {
        tiles: tiles.tiles(),
        ..Default::default()
    })?;
    runtime.set_chat_template(chat_template)?;
    steering.warn_on_provenance(&runtime);
    // The monitored direction is checked against the model before any
    // answer is sampled to read along it.
    if let Some((artifact, layer)) = &monitored {
        workflow::check_direction(&runtime, artifact, *layer)?;
    }
    let grammar = pattern.map(|pattern| runtime.grammar(pattern));
    // One plan for every prompt it steers, so the engine samples them in one
    // cohort and shares a prompt pass between equal prompts.
    let plan = runtime.steering_plan_composed(&inputs.steering(scope))?;
    // The learned edit joins the run's steering in one plan, so every pass
    // the plan reaches reads the edited states.
    let plan = match &intervention {
        Some((path, intervention)) => {
            intervention.check_fits(path, &runtime.model_id, runtime.hidden_size(), runtime.layer_count())?;
            let edits = std::collections::BTreeMap::from([(intervention.layer, intervention.edit(runtime.device())?)]);
            Some(match plan {
                Some(plan) => plan.with_edits(edits, runtime.dtype())?,
                None => ster::model::SteeringPlan::editing(edits, runtime.hidden_size(), runtime.dtype())?,
            })
        }
        None => plan,
    }
    .map(std::sync::Arc::new);
    let options = GenerationOptions {
        max_new_tokens,
        temperature,
        top_p,
        seed,
        shaping,
    };
    // The prompt's tokens as this run renders them: under the system turn
    // when one is given, as a user turn or raw text otherwise.
    let encode = |prompt: &str| -> Result<Vec<u32>> {
        match system.as_deref() {
            Some(system) => runtime.encode_conversation(&[
                ster::chat::Message {
                    role: "system",
                    content: system,
                },
                ster::chat::Message {
                    role: "user",
                    content: prompt,
                },
            ]),
            None => runtime.encode_prompt(prompt),
        }
    };
    // The condition read on `tokens`, said on the progress stream, and the
    // plan the answer is sampled with: none when the condition does not hold.
    let gate = |tokens: &[u32]| -> Result<(Option<ConditionReading>, bool)> {
        let Some(input) = &condition else {
            return Ok((None, true));
        };
        let reading = runtime.condition_reading(tokens, &input.condition())?;
        workflow::progress(format!(
            "condition at layer {}: similarity {} against threshold {}{}, so the answer is {}",
            reading.layer,
            reading.similarity,
            reading.threshold,
            if reading.below { " (steering at or below it)" } else { "" },
            if reading.holds { "steered" } else { "unsteered" }
        ));
        Ok((Some(reading), reading.holds))
    };
    // Every prompt's answer, sampled through the generation engine at most
    // `rows` at a time, each under the plan its condition leaves it, ended
    // at a stop text when one is given; with the condition read on each.
    let answers = |prompts: &[String], rows: usize| -> Result<Vec<Answered>> {
        let mut readings = Vec::with_capacity(prompts.len());
        let mut submissions = Vec::with_capacity(prompts.len());
        for (index, prompt) in prompts.iter().enumerate() {
            workflow::progress(format!("answering prompt {index} of {}", prompts.len()));
            let tokens = encode(prompt)?;
            let (reading, steered) = gate(&tokens)?;
            readings.push((reading, steered));
            submissions.push(Submission {
                stops: stop.clone(),
                steering: plan.clone().filter(|_| steered),
                grammar: grammar.clone(),
                ..Submission::new(tokens, options)
            });
        }
        let completions = runtime.sample_batch(submissions, rows, None)?;
        completions
            .into_iter()
            .zip(readings)
            .map(|(completion, (reading, steered))| {
                // Each answer's tokens read again after its prompt, under the
                // plan it was sampled with, along the monitored direction.
                let monitor = match &monitored {
                    Some((artifact, layer)) => Some(workflow::monitor(
                        &runtime,
                        artifact,
                        *layer,
                        (&completion.prompt, &completion.tokens),
                        plan.as_deref().filter(|_| steered),
                    )?),
                    None => None,
                };
                Ok(Answered { text: completion.text, reading, monitor })
            })
            .collect()
    };
    match (prompt_set, output) {
        (Some(set), Some(output)) => {
            // The answers' directory is made before the first prompt is
            // answered, so a path no file can be written at is refused
            // before the model's work, not after it.
            answers_directory(&output)?;
            // fallback: no --batch-rows answers the prompts one at a time.
            let rows = batch_rows.map_or(1, std::num::NonZeroUsize::get);
            let answers = set
                .prompts
                .iter()
                .zip(answers(&set.prompts, rows)?)
                .map(|(prompt, answered)| {
                    let mut record = dane::json!({ "prompt": prompt, "model_output": answered.text });
                    if let Some(reading) = &answered.reading {
                        record["condition"] = reading_json(reading);
                    }
                    if let Some(monitor) = &answered.monitor {
                        record["monitor"] = ster::json::value(monitor);
                    }
                    record
                })
                .collect::<Vec<_>>();
            let text = ster::json::pretty(&answers).into_bytes();
            // lifetime: the answers file the operator names with --output, kept until the operator removes it.
            std::fs::write(&output, text).map_err(|error| {
                let left = format!(
                    "all {} prompts were answered and their answers are lost; a file that was there may be emptied or cut short",
                    answers.len()
                );
                file::write::refusal("writing", ANSWERS, &output, &left, &error)
            })?;
            println!("{}", output.display());
        }
        _ => {
            // `#[arg(long, requires = "output")] prompts` and `#[arg(long,
            // requires = "prompts")] output` leave this arm only with neither
            // given, and `#[arg(long, required_unless_present = "prompts")]
            // prompt` then makes clap refuse a run without --prompt.
            let prompt =
                prompt.expect("clap requires --prompt unless --prompts and --output are given");
            let answered = match certification {
                Some(certification) => {
                    let tokens = runtime.encode_prompt(&prompt)?;
                    let (_, steered) = gate(&tokens)?;
                    certification.answer(&runtime, &prompt, plan.as_deref().filter(|_| steered), options)?
                }
                None if !image.is_empty() => runtime.sample_with_images(&prompt, &image, options)?.text,
                None if monitored.is_some() => {
                    // With --monitor the answer is printed as a document of
                    // its text and its tokens' scores.
                    let answered = answers(std::slice::from_ref(&prompt), 1)?.remove(0);
                    let document = dane::json!({
                        "model_output": answered.text,
                        "monitor": answered.monitor.as_ref().map(ster::json::value),
                    });
                    return super::super::super::answer(&document);
                }
                None => answers(std::slice::from_ref(&prompt), 1)?.remove(0).text,
            };
            println!("{answered}");
        }
    }
    Ok(())
}

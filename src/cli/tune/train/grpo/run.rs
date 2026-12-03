//! The `ster tune grpo` run: every setting refused before the prompts, the
//! rewards resolved before the policy loads, then the run and its report.

use super::*;

pub(in crate::cli::tune) fn grpo(args: GrpoArgs) -> Result<dane::Value> {
    let GrpoArgs {
        model,
        prompts,
        output,
        reward,
        group,
        turns,
        rollout_batch,
        kv_block_tokens,
        kv_blocks,
        user_model,
        user_revision,
        environment,
        iterations,
        beta,
        rank,
        alpha,
        rank_stabilized,
        dora,
        full,
        train_vision,
        targets,
        layers,
        learning_rate,
        accumulation,
        warmup_steps,
        max_grad_norm,
        max_new_tokens,
        temperature,
        top_p,
        max_sequence,
        chat_template,
        precision,
        seed,
        durable,
        memory,
        objective,
        servers,
    } = args;
    let device = model.device;
    let subject = "group-relative policy optimization";
    ster::lora::refuse_full(full, train_vision, subject)?;
    let spec = ster::lora::Spec { vision: train_vision, ..super::super::adapter_spec(subject, full, precision, (rank, alpha, rank_stabilized, dora), (&targets, &layers), seed)? };
    let mut options = GrpoOptions {
        spec,
        group,
        turns,
        rollout_batch,
        pool: ster::runtime::PoolSettings {
            block_tokens: kv_block_tokens,
            blocks: kv_blocks,
        },
        iterations,
        beta,
        learning_rate,
        accumulation,
        warmup_steps,
        max_grad_norm,
        max_sequence,
        generation: GenerationOptions {
            max_new_tokens,
            temperature,
            top_p: Some(top_p),
            seed,
            // Policy optimization scores the very distribution it samples
            // from, so nothing reshapes it.
            shaping: ster::Shaping::NONE,
        },
        durable: durable.durable(full, subject)?,
        identity: Default::default(),
        objective: objective.objective(),
        servers: servers.servers(&model.model, model.revision.as_deref(), device)?,
    };
    // Every setting is refused before the prompts, a reward or a weight
    // are read.
    options.check(user_model.as_deref(), environment.as_deref())?;
    let prompt_set = PromptSet::load(&prompts)?;
    options.identity = tune::identity(
        &model.model,
        model.revision.as_deref(),
        &[("prompts", prompts.as_path())],
        json!(format!("{chat_template:?}")),
        json!(format!("{precision:?}")),
    )?;
    // Where the rewards come from is resolved before the policy is
    // loaded: a reward artifact for the wrong checkpoint, or an
    // environment address that is no address, should be refused before an
    // operator waits out a policy load to hear it.
    let judge = match environment.as_deref() {
        Some(url) => Judge::Environment(Environment::parse(url)?),
        None => Judge::Reward(Reward::parse(
            &reward,
            &model.model,
            model.revision.as_deref(),
            device,
        )?),
    };
    let user = user_model
        .as_deref()
        .map(|name| UserSimulator::load(name, user_revision.as_deref(), device, precision))
        .transpose()?;
    let (mut runtime, varmap, full_source) = super::super::trainable(
        &model.model,
        model.revision.as_deref(),
        device,
        &options.spec,
        precision,
        &options.durable,
    )?;
    memory.apply(&mut runtime)?;
    let chat = runtime.set_chat_template(chat_template)?;
    let play = match &judge {
        Judge::Environment(environment) => Play::Environment(environment),
        Judge::Reward(source) => Play::Scored {
            reward: source,
            requested: reward.as_str(),
            user: user.as_ref().zip(user_model.as_deref()),
        },
    };
    let report = tune::grpo(&runtime, &varmap, &prompt_set, play, &options)?;
    let mut report = ster::json::value(&report);
    chat.annotate(&mut report)?;
    note_precision(&mut report, precision)?;
    note_optimizer(&mut report, &options.durable);
    super::super::finish_trained(&runtime, &varmap, full_source.as_ref(), &options.spec, report, &output, &options.durable)
}

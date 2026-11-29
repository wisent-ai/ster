//! The DPO run: the pairs encoded and their reference scored once, then
//! every epoch's shuffled steps, checkpointed and tracked on the held-out
//! pairs, and the report of what the run did.

use super::*;

/// Trains the adapters `varmap` owns to prefer each pair's positive side.
///
/// `runtime` must be the one `Runtime::load_trainable` returned alongside
/// `varmap`; the two are a pair, and passing a plain `Runtime` here would
/// produce a run whose optimizer has no variables to step and whose reference
/// pass is indistinguishable from its policy pass.
pub fn dpo(
    runtime: &Runtime,
    varmap: &VarMap,
    pairs: &PairSet,
    options: &DpoOptions,
) -> Result<DpoReport> {
    options.check()?;
    pairs.validate(&pair_set_label(pairs))?;
    options.loss.admit(pairs, SUBJECT)?;
    let Trainable {
        spec,
        vars: _,
        tensors,
        parameters,
        limit,
    } = options.preflight().open(runtime, varmap, &options.spec)?;

    let mut encoded: Vec<Scored> = encode_pairs(runtime, pairs, limit, "train on", true)?
        .into_iter()
        .map(Scored::new)
        .collect();
    // Each pair's images read once, beside it; both of its sides read them.
    let pixels: Vec<Vec<Tensor>> = encoded
        .iter()
        .map(|scored| runtime.image_pixels(&pairs.pairs[scored.pair.index].images))
        .collect::<Result<_>>()?;
    // ORPO and SimPO read no reference, so none is scored: each pair's
    // reference stays zero and its log-ratio is the policy's own.
    if options.loss.reads_reference() {
        reference_scores(runtime, &mut encoded, options.batch, &pixels)?;
    }
    // The held-out pairs are encoded and their reference scored once, as the
    // training pairs are, so a held-out pair the loss cannot read is refused
    // before the first gradient.
    let held = match &options.validation {
        Some((set, _)) => {
            set.validate(&pair_set_label(set))?;
            options.loss.admit(set, SUBJECT)?;
            let mut scored: Vec<Scored> = encode_pairs(runtime, set, limit, "score as held out", true)?
                .into_iter()
                .map(Scored::new)
                .collect();
            let held_pixels: Vec<Vec<Tensor>> = scored
                .iter()
                .map(|pair| runtime.image_pixels(&set.pairs[pair.pair.index].images))
                .collect::<Result<_>>()?;
            if options.loss.reads_reference() {
                reference_scores(runtime, &mut scored, options.batch, &held_pixels)?;
            }
            Some((scored, held_pixels))
        }
        None => None,
    };

    let mut fingerprint = options.fingerprint();
    let images = image_digests(pairs.pairs.iter().map(|pair| pair.images.as_slice()))?;
    if !images.is_empty() {
        fingerprint.insert("image_sha256".to_owned(), dane::Value::from(images));
    }
    let (mut optimizer, resumed, mut running) = run::start::<Running>(
        varmap,
        options.learning_rate,
        options.max_grad_norm,
        &options.durable,
        &fingerprint,
        SUBJECT,
    )?;
    let mut checkpoints = Vec::new();

    // A pair's two sides go through the same forward, so the width its rows
    // are padded to is the longer of the two; grouping on that is grouping on
    // what the padding actually costs.
    let lengths: Vec<usize> = encoded
        .iter()
        .map(|scored| scored.pair.chosen.len().max(scored.pair.rejected.len()))
        .collect();
    let scale = batch::divisor(options.batch, options.accumulation);
    let total_steps =
        batch::steps_per_epoch(encoded.len(), options.batch, options.accumulation) * options.epochs;
    let mut order: Vec<usize> = encoded.iter().enumerate().map(|(slot, _)| slot).collect();
    let preference = Preference {
        loss: options.loss,
        beta: options.beta,
        settings: options.settings,
    };
    let mut tracker = options
        .validation
        .as_ref()
        .map(|(_, validation)| Tracker::new(*validation, total_steps));

    for epoch in 0..options.epochs {
        // Reseeded per epoch, exactly as supervised fine-tuning is; a resumed
        // run replays the shuffles of the epochs it skips.
        let mut rng = StdRng::seed_from_u64(options.seed + epoch as u64);
        order.shuffle(&mut rng);
        let plans = batch::plan(&order, &lengths, options.batch, options.accumulation);
        let remaining = match &resumed {
            Some(position) if position.pass > epoch => continue,
            Some(position) if position.pass == epoch => position.remaining(&plans, SUBJECT)?,
            _ => {
                running.steps.clear();
                running.epoch = Totals::default();
                &plans[..]
            }
        };
        let mut summary = Summary::from(&running.epoch);

        for plan in remaining {
            // This rank's shard of the step; the whole step on one process.
            let plan = &run::shard(&optimizer, plan, options.batch);
            run::schedule_step(
                &mut optimizer,
                options.learning_rate,
                total_steps,
                options.warmup_steps,
            );
            // `batch` pairs per forward — the chosen side then the rejected
            // one, right-padded to a common width and masked so neither side
            // reads the other's filler — and `accumulation` forwards per
            // optimizer step. Each pair's loss is divided by the constant
            // `accumulation * batch`, so a short tail steps proportionally
            // smaller rather than as far as a full step.
            let mut summed: Option<Tensor> = None;
            let mut losses: Vec<f64> = Vec::with_capacity(plan.units);
            for forward in &plan.forwards {
                let mut take = || -> Result<()> {
                    let rows: Vec<&[u32]> = forward
                        .iter()
                        .flat_map(|&slot| {
                            [
                                encoded[slot].pair.chosen.as_slice(),
                                encoded[slot].pair.rejected.as_slice(),
                            ]
                        })
                        .collect();
                    let sides = rows.len() / forward.len();
                    let read = batch::read_rows_at(&rows, options.batch, sides, |start, pass| {
                        let held = batch::row_images(&pixels, forward, sides, start, pass.len());
                        if held.is_empty() {
                            runtime.forward_train_rows(pass)
                        } else {
                            let images = runtime.image_features(&held)?;
                            runtime.forward_train_image_rows(pass, images)
                        }
                    })?;
                    for (pair_rows, &slot) in read.chunks_exact(sides).zip(forward) {
                        let scored = &encoded[slot];
                        let [chosen, rejected] = pair_rows else {
                            unreachable!("every pair is read as its two sides");
                        };
                        let value = step_loss(runtime, scored, chosen, rejected, preference)
                            .map_err(|error| {
                                crate::failures::amend(
                                    error,
                                    format!("it was pair {}", scored.pair.index),
                                )
                            })?;
                        losses.push(value.loss);
                        summary.record(&value);
                        let scaled = (value.tensor / scale)?;
                        summed = Some(match summed.take() {
                            Some(total) => (total + scaled)?,
                            None => scaled,
                        });
                    }
                    Ok(())
                };
                take().map_err(|error| optimizer.failed(error))?;
            }
            optimizer.backward_summed(summed, plan.forwards.len(), plan.units, "pair")?;

            let group_mean = (losses.iter().sum::<f64>() / plan.units as f64) as f32;
            running.first_loss.get_or_insert(group_mean);
            running.final_loss = Some(group_mean);
            running.steps.push(group_mean);
            running.epoch = Totals::from(&summary);
            let step = optimizer.rates.len();
            workflow::progress(format!(
                "epochs done {}/{} step {step}/{total_steps} pair {}/{} loss {group_mean:.4} accuracy {:.3}",
                running.finished.len(),
                options.epochs,
                summary.pairs,
                encoded.len(),
                summary.accuracy()
            ));
            run::keep(
                &options.durable,
                &optimizer,
                &fingerprint,
                epoch,
                running.steps.len(),
                &running,
                &mut checkpoints,
            )?;
            if let Some(tracker) = tracker.as_mut().filter(|tracker| tracker.due(step)) {
                let (scored, held_pixels) = held.as_ref().expect("a tracker exists only with held-out pairs");
                tracker.record(step, held_out(runtime, scored, held_pixels, options.batch, preference)?, varmap)?;
            }
        }

        running.finished.push(Totals::from(&summary));
        workflow::progress(format!(
            "epochs done {}/{} mean loss {:.4} accuracy {:.3} reward margin {:.4}",
            running.finished.len(),
            options.epochs,
            summary.mean_loss(),
            summary.accuracy(),
            summary.mean_margin()
        ));
    }

    let (Some(first_loss), Some(final_loss), Some(last)) = (
        running.first_loss,
        running.final_loss,
        running.finished.last(),
    ) else {
        return Err(Position::unreported(resumed.as_ref(), SUBJECT));
    };
    let steps = optimizer.rates.len();
    let validation = tracker.map(|tracker| tracker.finish(varmap, steps)).transpose()?;
    let epoch_summary = Summary::from(last);
    Ok(DpoReport {
        loss: options.loss.name().to_owned(),
        beta: options.beta,
        gamma: options.settings.gamma,
        lambda: options.settings.lambda,
        desirable_weight: options.settings.desirable_weight,
        undesirable_weight: options.settings.undesirable_weight,
        pairs: pairs.pairs.len(),
        trained_pairs: encoded.len(),
        skipped_long: pairs.pairs.len() - encoded.len(),
        epochs: options.epochs,
        steps: optimizer.rates.len(),
        trainable_tensors: tensors,
        trainable_parameters: parameters,
        first_loss,
        final_loss,
        mean_final_epoch_loss: epoch_summary.mean_loss(),
        accuracy: epoch_summary.accuracy(),
        mean_reward_margin: epoch_summary.mean_margin(),
        mean_chosen_reward: epoch_summary.mean_chosen(),
        mean_rejected_reward: epoch_summary.mean_rejected(),
        rank: spec.rank,
        alpha: spec.alpha,
        targets: spec
            .targets
            .iter()
            .map(|target| target.name().to_owned())
            .collect(),
        layers: spec.layers.clone(),
        learning_rate: options.learning_rate,
        accumulation: options.accumulation,
        batch: options.batch,
        resumed_from: resumed.map(|position| position.step),
        checkpoints,
        validation,
    })
}

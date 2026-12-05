//! The supervised fine-tuning run: the examples encoded once, then every
//! epoch's shuffled steps, checkpointed and tracked on the held-out set.

use super::*;

/// Trains the adapters `varmap` owns against `examples`.
///
/// `runtime` must be the one `Runtime::load_trainable` returned alongside
/// `varmap`; the two are a pair, and passing a plain `Runtime` here would
/// produce a run whose optimizer has no variables to step.
pub fn sft(
    runtime: &Runtime,
    varmap: &VarMap,
    examples: &ExampleSet,
    options: &SftOptions,
) -> Result<SftReport> {
    examples.validate(&examples.label())?;
    let Trainable {
        spec,
        vars: _,
        tensors: trainable_tensors,
        parameters: trainable_parameters,
        limit,
    } = options.preflight().open(runtime, varmap, &options.spec)?;

    // Tokenized once, up front. Encoding is deterministic, so repeating it per
    // epoch would buy nothing, and doing it here means the skip report is
    // complete before the first gradient is taken.
    let encoded = encode_examples(runtime, examples, limit, "train on", true, options.reasoning_loss)?;
    // A packed run is refused on a model that cannot read packed rows, and
    // for examples with images, before the first gradient.
    if let Some(pack) = options.pack {
        if let Some(why) = runtime.packing_unfit() {
            return Err(crate::failures::refuse(
                &crate::failures::tune::settings::PACK_UNFIT,
                &[("model", &runtime.model_id), ("why", why), ("pack", &pack.to_string())],
            ));
        }
        if let Some((index, _, _, _)) = encoded.iter().find(|(index, _, _, _)| !examples.examples[*index].images.is_empty()) {
            return Err(crate::failures::refuse(
                &crate::failures::tune::settings::PACK_IMAGES,
                &[
                    ("set", &examples.label()),
                    ("index", &index.to_string()),
                    ("pack", &pack.to_string()),
                    ("count", &examples.examples[*index].images.len().to_string()),
                ],
            ));
        }
    }
    // Every example's images read and preprocessed once, beside it, so an
    // image that does not decode is refused before the first gradient.
    let pixels: Vec<Vec<Tensor>> = encoded
        .iter()
        .map(|(index, _, _, _)| runtime.image_pixels(&examples.examples[*index].images))
        .collect::<Result<_>>()?;

    let mut fingerprint = options.fingerprint();
    // A set with images is fingerprinted by their bytes as well; a text set's
    // fingerprint keeps the keys it always had.
    let images = image_digests(examples.examples.iter().map(|example| example.images.as_slice()))?;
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

    let lengths: Vec<usize> = encoded.iter().map(|(_, ids, _, _)| ids.len()).collect();
    let scale = batch::divisor(options.batch, options.accumulation);
    let total_steps =
        batch::steps_per_epoch(encoded.len(), options.batch, options.accumulation) * options.epochs;
    let mut order: Vec<usize> = encoded.iter().enumerate().map(|(slot, _)| slot).collect();
    let mut tracker = options
        .validation
        .as_ref()
        .map(|(_, validation)| Tracker::new(*validation, total_steps));
    // The held-out examples' loss through the weights the last step left,
    // scored as `ster tune evaluate` scores a checkpoint.
    let held_out = || -> Result<f64> {
        let (set, _) = options.validation.as_ref().expect("a tracker exists only with a held-out set");
        let scoring = EvaluateOptions { max_sequence: options.max_sequence, batch: options.batch };
        Ok(evaluate(runtime, set, None, &scoring)?.loss)
    };

    for epoch in 0..options.epochs {
        // Reseeded per epoch rather than carried across epochs so that a run
        // is reproducible from `seed` alone; a resumed run replays the
        // shuffles of the epochs it skips, because each one shuffles the
        // order the one before left.
        let mut rng = StdRng::seed_from_u64(options.seed + epoch as u64);
        order.shuffle(&mut rng);
        let plans = batch::plan(&order, &lengths, options.batch, options.accumulation);
        let remaining = match &resumed {
            Some(position) if position.pass > epoch => continue,
            Some(position) if position.pass == epoch => position.remaining(&plans, SUBJECT)?,
            _ => {
                running.epoch_losses.clear();
                running.epoch_units.clear();
                &plans[..]
            }
        };

        for plan in remaining {
            // This rank's shard of the step; the whole step on one process.
            let plan = &run::shard(&optimizer, plan, options.batch);
            run::schedule_step(
                &mut optimizer,
                options.learning_rate,
                total_steps,
                options.warmup_steps,
            );
            // `batch` examples per forward, `accumulation` forwards per
            // optimizer step, each forward right-padded with a mask that hides
            // the future and the filler. The per-example loss is divided by the
            // constant `accumulation * batch`, so a short tail step moves the
            // weights proportionally less than a full one.
            let mut summed: Option<Tensor> = None;
            let mut losses: Vec<f64> = Vec::with_capacity(plan.units);
            for forward in &plan.forwards {
                let mut take = || -> Result<()> {
                    let rows: Vec<&[u32]> = forward
                        .iter()
                        .map(|&slot| encoded[slot].1.as_slice())
                        .collect();
                    // One sequence is one example; a pass reads the images of
                    // its own examples, in order, at their image tokens.
                    let sides = rows.len() / forward.len();
                    let read = match options.pack {
                        // The forward's examples laid end to end, in order,
                        // a new row begun when the next would overflow one.
                        Some(pack) => {
                            let mut packed: Vec<Vec<&[u32]>> = Vec::new();
                            let mut filled = 0;
                            for &row in &rows {
                                let fits = !packed.is_empty() && filled + row.len() <= pack;
                                if fits {
                                    packed.last_mut().expect("a row fits only beside an earlier one").push(row);
                                    filled += row.len();
                                } else {
                                    packed.push(vec![row]);
                                    filled = row.len();
                                }
                            }
                            runtime.forward_train_packed(&packed)?
                        }
                        None => batch::read_rows_at(&rows, options.batch, sides, |start, pass| {
                            let held = batch::row_images(&pixels, forward, sides, start, pass.len());
                            if held.is_empty() {
                                runtime.forward_train_rows(pass)
                            } else {
                                let images = runtime.image_features(&held)?;
                                runtime.forward_train_image_rows(pass, images)
                            }
                        })?,
                    };
                    for (position, &slot) in forward.iter().enumerate() {
                        let (index, ids, boundary, targets) = &encoded[slot];
                        let value = loss::completion_loss(&read[position], ids, *boundary, targets.as_deref(), runtime)
                            .map_err(|error| {
                                crate::failures::amend(
                                    error,
                                    format!("it was the loss of example {index}"),
                                )
                            })?;
                        losses.push(value.to_scalar::<f32>()? as f64);
                        let scaled = (value / scale)?;
                        summed = Some(match summed.take() {
                            Some(total) => (total + scaled)?,
                            None => scaled,
                        });
                    }
                    Ok(())
                };
                take().map_err(|error| optimizer.failed(error))?;
            }
            optimizer.backward_summed(summed, plan.forwards.len(), plan.units, "example")?;

            let group_loss: f64 = losses.iter().sum();
            let step_loss = (group_loss / plan.units as f64) as f32;
            running.epoch_losses.push(group_loss);
            running.epoch_units.push(plan.units);
            running.first_loss.get_or_insert(step_loss);
            running.final_loss = Some(step_loss);
            let step = optimizer.rates.len();
            let seen: usize = running.epoch_units.iter().sum();
            workflow::progress(format!(
                "epochs done {}/{} step {step}/{total_steps} example {seen}/{} loss {step_loss:.4}",
                running.epoch_means.len(),
                options.epochs,
                encoded.len()
            ));
            run::keep(
                &options.durable,
                &optimizer,
                &fingerprint,
                epoch,
                running.epoch_units.len(),
                &running,
                &mut checkpoints,
            )?;
            if let Some(tracker) = tracker.as_mut().filter(|tracker| tracker.due(step)) {
                tracker.record(step, held_out()?, varmap)?;
            }
        }

        if running.epoch_units.is_empty() {
            // Only a checkpoint can bring a run to an epoch it took no step
            // in: one that was not resumed takes `_ => &plans[..]`, every
            // step of a plan `Position::unreported` shows is never empty.
            let position = resumed
                .as_ref()
                .expect("a run that was not resumed steps in every epoch");
            return Err(position.epoch_lossless(SUBJECT, epoch));
        }
        let seen: usize = running.epoch_units.iter().sum();
        let epoch_mean = (running.epoch_losses.iter().sum::<f64>() / seen as f64) as f32;
        running.epoch_means.push(epoch_mean);
        workflow::progress(format!(
            "epochs done {}/{} mean loss {epoch_mean:.4}",
            running.epoch_means.len(),
            options.epochs
        ));
    }

    let (Some(first_loss), Some(final_loss), Some(&mean_final_epoch_loss)) = (
        running.first_loss,
        running.final_loss,
        running.epoch_means.last(),
    ) else {
        return Err(Position::unreported(resumed.as_ref(), SUBJECT));
    };
    let steps = optimizer.rates.len();
    let validation = tracker.map(|tracker| tracker.finish(varmap, steps)).transpose()?;
    Ok(SftReport {
        examples: examples.examples.len(),
        trained_examples: encoded.len(),
        skipped_long: examples.examples.len() - encoded.len(),
        epochs: options.epochs,
        steps: optimizer.rates.len(),
        trainable_tensors,
        trainable_parameters,
        first_loss,
        final_loss,
        mean_final_epoch_loss,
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

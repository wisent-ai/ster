//! decide — calibrated decision training, Ster's RLCD.
//!
//! A decision is read from the model's next-token distribution over answer
//! letters at the end of a prompt ([`crate::decide`]). This objective trains
//! LoRA adapters so that distribution is right *and honest*: the loss is the
//! negative log-probability of the correct letter after the distribution is
//! restricted to the letters on offer. That is a proper scoring rule — the
//! only way to minimize it in expectation is to report the true probability —
//! so a model trained this way is pushed toward calibration rather than
//! toward confidence, which is the whole difference between a decision and a
//! generated answer.
//!
//! Three things about the rows are decisions rather than defaults:
//!
//! * **Every cyclic order is a training row.** A question with *n* options
//!   contributes *n* rows, each with the options under different letters and
//!   the label moved accordingly. The letter is therefore never predictive,
//!   and the model cannot lower the loss by learning a letter prior — it has
//!   to read the state. Reading uses the same orders, so training and reading
//!   see the same distribution of prompts.
//! * **The distribution is restricted before the loss.** Mass the model puts
//!   on any token that is not an answer letter is ignored, so the objective
//!   never teaches the model to stop writing prose in general — only to put
//!   its answer mass in the right place relative to the other letters. Every
//!   spelling a letter has in the vocabulary is summed, as the reader sums it.
//! * **An over-long rendering is skipped, not truncated.** A cut state is a
//!   different state, and a label for a state the model did not see is noise.
//!
//! A run given a checkpoint directory writes its state there every
//! `--checkpoint-every` steps, and a run given `--resume` continues from the
//! newest one exactly where it stopped, as supervised fine-tuning does.

mod options;
mod rows;

use wisent_errors::Fallible as Result;
use candle_core::Tensor;
use candle_nn::VarMap;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

pub use options::{DecideOptions, DecideReport};

use super::super::{batch, checkpoint::Position, encode::image_digests, preflight::Trainable, run};
use crate::{decide::ExampleSet, runtime::Runtime, workflow};
use options::{Running, SUBJECT};
use rows::{Rows, decision_loss, training_rows};

/// Trains the adapters `varmap` owns against the labelled questions in
/// `examples`.
pub fn decide(
    runtime: &Runtime,
    varmap: &VarMap,
    examples: &ExampleSet,
    options: &DecideOptions,
) -> Result<DecideReport> {
    examples.validate()?;
    let Trainable {
        spec,
        vars: _,
        tensors: trainable_tensors,
        parameters: trainable_parameters,
        limit,
    } = options.preflight().open(runtime, varmap, &options.spec)?;

    let Rows {
        rows,
        questions,
        rendered,
        skipped_long,
    } = training_rows(runtime, examples, options.permutations, limit)?;

    // Each example's images read once; every rendering of it reads them.
    let example_pixels: Vec<Vec<Tensor>> = examples
        .examples
        .iter()
        .map(|example| runtime.image_pixels(&example.request.images))
        .collect::<Result<_>>()?;
    let pixels: Vec<Vec<Tensor>> = rows.iter().map(|row| example_pixels[row.example].clone()).collect();
    let mut fingerprint = options.fingerprint();
    let images = image_digests(examples.examples.iter().map(|example| example.request.images.as_slice()))?;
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

    let lengths: Vec<usize> = rows.iter().map(|row| row.ids.len()).collect();
    let scale = batch::divisor(options.batch, options.accumulation);
    let total_steps =
        batch::steps_per_epoch(rows.len(), options.batch, options.accumulation) * options.epochs;
    let mut order: Vec<usize> = rows.iter().enumerate().map(|(slot, _)| slot).collect();

    for epoch in 0..options.epochs {
        // Reseeded per epoch so a run is reproducible from `seed` alone; a
        // resumed run replays the shuffles of the epochs it skips.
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
            let mut summed: Option<Tensor> = None;
            let mut losses: Vec<f64> = Vec::with_capacity(plan.units);
            for forward in &plan.forwards {
                let mut take = || -> Result<()> {
                    let ids: Vec<&[u32]> = forward
                        .iter()
                        .map(|&slot| rows[slot].ids.as_slice())
                        .collect();
                    // One sequence is one row; a pass reads its rows' images.
                    let sides = ids.len() / forward.len();
                    let read = batch::read_rows_at(&ids, options.batch, sides, |start, pass| {
                        let held = batch::row_images(&pixels, forward, sides, start, pass.len());
                        if held.is_empty() {
                            runtime.forward_train_rows(pass)
                        } else {
                            let images = runtime.image_features(&held)?;
                            runtime.forward_train_image_rows(pass, images)
                        }
                    })?;
                    for (logits, &slot) in read.iter().zip(forward) {
                        let value = decision_loss(logits, &rows[slot], runtime)?;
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
            optimizer.backward_summed(summed, plan.forwards.len(), plan.units, "row")?;

            let group_loss: f64 = losses.iter().sum();
            let step_loss = (group_loss / plan.units as f64) as f32;
            running.epoch_losses.push(group_loss);
            running.epoch_units.push(plan.units);
            running.first_loss.get_or_insert(step_loss);
            running.final_loss = Some(step_loss);
            let step = optimizer.rates.len();
            let seen: usize = running.epoch_units.iter().sum();
            workflow::progress(format!(
                "epochs done {}/{} step {step}/{total_steps} row {seen}/{} loss {step_loss:.4}",
                running.epoch_means.len(),
                options.epochs,
                rows.len()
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
    Ok(DecideReport {
        examples: examples.examples.len(),
        questions,
        rows: rendered,
        trained_rows: rows.len(),
        skipped_long,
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
        permutations: options.permutations,
        resumed_from: resumed.map(|position| position.step),
        checkpoints,
    })
}

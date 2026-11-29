//! One iteration's rounds. A round draws a rollout batch — `--accumulation`
//! prompts' groups, or with `--resample-uniform-groups` the groups whose
//! rewards differ ([`draws`]) — then takes `--updates-per-batch` passes over
//! it, each pass in `--mini-batches` optimizer steps. With neither flag a
//! round is one batch and one step, exactly as the loop always took it.
//!
//! Every rank takes the same steps in the same order: a rank splits its
//! own groups into as many mini-batches as every other rank, and a step a
//! rank has nothing for still takes its part in the average.

mod draws;

use std::collections::BTreeMap;
use std::ops::Range;

use wisent_errors::Fallible as Result;
use candle_core::{Device, Tensor};
use dane::Value;

use super::super::super::super::{
    checkpoint::{Position, optimizer::AdamW},
    run,
};
use super::super::GrpoOptions;
use super::super::group::{Group, group_loss, hold};
use super::super::running::{Running, SUBJECT};
use super::super::totals::Totals;
use super::Aggregate;
use crate::{
    distributed::Group as Ranks,
    failures::{
        amend, refuse,
        tune::updates::{GROUPS_UNIFORM, TRUNCATED_ALL},
    },
    runtime::Runtime,
    workflow,
};

/// Draws the groups of this rank's `slots`, prompt indices in order, from
/// the run's draw counter, which it advances, after `steps` optimizer
/// steps. Every rank calls it as many times as every other.
pub(in super::super) trait Sample: FnMut(&[usize], &mut u64, usize) -> Result<Vec<Group>> {}

impl<F: FnMut(&[usize], &mut u64, usize) -> Result<Vec<Group>>> Sample for F {}

/// What the rounds of a run read and move.
pub(in super::super) struct Session<'a> {
    pub(in super::super) runtime: &'a Runtime,
    pub(in super::super) options: &'a GrpoOptions,
    pub(in super::super) optimizer: &'a mut AdamW,
    pub(in super::super) running: &'a mut Running,
    pub(in super::super) fingerprint: &'a BTreeMap<String, Value>,
    pub(in super::super) checkpoints: &'a mut Vec<usize>,
    /// The optimizer steps of the whole run, for the schedule.
    pub(in super::super) total_steps: usize,
}

/// One round's rollout batch on this rank.
struct Drawn {
    /// Prompts of the pass the round drew, on every rank together.
    taken: usize,
    /// This rank's groups, each with its prompt's index.
    groups: Vec<(usize, Group)>,
    /// Groups this rank dropped because their rewards were all equal.
    dropped: usize,
    /// Groups the batch holds on every rank together.
    global: usize,
}

/// Runs pass `iteration` over `order`, from where `resumed` stopped when it
/// stopped in this pass, and hands back its totals.
pub(in super::super) fn iteration(
    session: &mut Session<'_>,
    iteration: usize,
    order: &[usize],
    resumed: Option<&Position>,
    sample: &mut impl Sample,
) -> Result<Totals> {
    let options = session.options;
    let objective = &options.objective;
    let (mut rest, mut totals) = match resumed {
        Some(position) if position.pass == iteration => (
            objective.remaining(position, order, options.accumulation, SUBJECT)?,
            Totals::from(&session.running.totals),
        ),
        _ => (order, Totals::default()),
    };
    // A checkpoint is written only after a step, so a pass resumed into has
    // stepped already.
    let mut stepped_any = resumed.is_some_and(|position| position.pass == iteration);
    let mut drew_any = false;
    while !rest.is_empty() {
        let drawn = match objective.resample {
            None => fixed(session, &rest[..options.accumulation.min(rest.len())], &mut *sample)?,
            Some(resample) => draws::informative(session, rest, resample, &mut *sample)?,
        };
        rest = &rest[drawn.taken..];
        totals.dropped += drawn.dropped;
        let drawn_groups = drawn.global;
        let stepped = train(session, drawn.groups, drawn.global, &mut totals)?;
        stepped_any |= stepped;
        drew_any |= drawn_groups > usize::MIN;
        session.running.totals = (&totals).into();
        if stepped {
            run::keep(
                &options.durable,
                session.optimizer,
                session.fingerprint,
                iteration,
                objective.within(order.len() - rest.len(), options.accumulation),
                &*session.running,
                session.checkpoints,
            )?;
        }
    }
    if !stepped_any {
        return Err(unstepped(objective, options.generation.max_new_tokens, iteration, &totals, drew_any));
    }
    Ok(totals)
}

/// The refusal of pass `iteration`, which took no step: dynamic sampling
/// found no group whose rewards differ, or `--mask-truncated` left out every
/// completion of the groups it `drew`. Every rank decides it from counts
/// summed over the ranks, so every rank refuses together.
fn unstepped(
    objective: &super::Objective,
    budget: usize,
    iteration: usize,
    totals: &Totals,
    drew: bool,
) -> wisent_errors::Fault {
    let iteration = (iteration + 1).to_string();
    match objective.resample {
        Some(resample) if !drew => refuse(
            &GROUPS_UNIFORM,
            &[
                ("iteration", &iteration),
                ("dropped", &totals.dropped.to_string()),
                ("cap", &resample.max_extra_draws.to_string()),
            ],
        ),
        _ => refuse(&TRUNCATED_ALL, &[("iteration", &iteration), ("budget", &budget.to_string())]),
    }
}

/// The groups of `block`, the round's prompts, on this rank.
fn fixed(session: &mut Session<'_>, block: &[usize], sample: &mut impl Sample) -> Result<Drawn> {
    // This rank's shard of the step's prompts; all of them on one process.
    let slots = run::shard_slots(session.optimizer, block);
    let groups = draw(session, &slots, sample)?;
    Ok(Drawn {
        taken: block.len(),
        groups: slots.into_iter().zip(groups).collect(),
        dropped: usize::MIN,
        global: block.len(),
    })
}

/// Samples the groups of `slots`, saying so first.
fn draw(session: &mut Session<'_>, slots: &[usize], sample: &mut impl Sample) -> Result<Vec<Group>> {
    let options = session.options;
    workflow::progress(format!(
        "iterations done {}/{} prompts {slots:?} sampling {} completions each, {} per pass",
        session.running.history.len(),
        options.iterations,
        options.group,
        options.rollout_batch
    ));
    let steps = session.optimizer.rates.len();
    sample(slots, &mut session.running.draw, steps).map_err(|error| session.optimizer.failed(error))
}

/// Takes `--updates-per-batch` passes over this rank's `groups`, of the
/// `global` the batch holds on every rank, each pass in `--mini-batches`
/// optimizer steps, and says whether it took any. The losses of the first
/// pass are the ones reported, the loss of the policy that sampled them.
fn train(session: &mut Session<'_>, mut groups: Vec<(usize, Group)>, global: usize, totals: &mut Totals) -> Result<bool> {
    let options = session.options;
    let objective = &options.objective;
    if global == usize::MIN {
        return Ok(false);
    }
    if !objective.on_policy() {
        for (index, group) in &mut groups {
            hold(session.runtime, group, options).map_err(|error| {
                session.optimizer.failed(amend(error, format!("it was holding the log-probabilities of prompt {index}")))
            })?;
        }
    }
    let parts = objective.mini_batches().min(global);
    let local = groups.len();
    let bounds: Vec<Range<usize>> = (0..parts).map(|part| part * local / parts..(part + 1) * local / parts).collect();
    let divisors = divisors(session, &groups, &bounds)?;
    let mut first = Vec::with_capacity(local);
    let mut stepped = false;
    for update in 0..objective.updates() {
        for (range, divisor) in bounds.iter().zip(&divisors) {
            // No rank holds a token this mini-batch keeps.
            let Some(divisor) = *divisor else { continue };
            run::schedule_step(session.optimizer, options.learning_rate, session.total_steps, options.warmup_steps);
            let mut summed: Option<Tensor> = None;
            for (index, group) in &groups[range.clone()] {
                let loss = group_loss(session.runtime, group, options).map_err(|error| {
                    session.optimizer.failed(amend(error, format!("it was the loss of prompt {index}")))
                })?;
                if update == usize::MIN {
                    totals.record(group, &loss);
                    first.push(loss.value);
                }
                let Some(tensor) = loss.tensor else { continue };
                let scaled = (tensor / divisor)
                    .and_then(|scaled| match summed.take() {
                        Some(total) => total + scaled,
                        None => Ok(scaled),
                    })
                    .map_err(|error| session.optimizer.failed(error.into()))?;
                summed = Some(scaled);
            }
            session.optimizer.backward_summed(summed, range.len(), range.len(), "prompt")?;
            stepped = true;
        }
    }
    if stepped {
        let group_mean = (first.iter().sum::<f64>() / first.len() as f64) as f32;
        session.running.first_loss.get_or_insert(group_mean);
        session.running.final_loss = Some(group_mean);
        workflow::progress(format!(
            "iterations done {}/{} step {}/{} loss {group_mean:.4} reward {:.4} kl {:.5}",
            session.running.history.len(),
            options.iterations,
            session.optimizer.rates.len(),
            session.total_steps,
            totals.mean_reward(),
            totals.mean_kl()
        ));
    }
    Ok(stepped)
}

/// What each mini-batch of `bounds`' summed loss is divided by, `None` for
/// one in which no rank keeps a token. Under `--aggregate sequence`, the
/// share of the step's groups a mini-batch is — `--accumulation` for a
/// round of one step, as the loop always divided — so every rank divides
/// by the same constant; under `--aggregate token`, the tokens the
/// mini-batch keeps on every rank together.
fn divisors(session: &Session<'_>, groups: &[(usize, Group)], bounds: &[Range<usize>]) -> Result<Vec<Option<f64>>> {
    let options = session.options;
    let objective = &options.objective;
    let sequence = objective.step_groups(options.accumulation) as f64 / bounds.len() as f64;
    if objective.aggregate == Aggregate::Sequence && !objective.mask_truncated {
        return Ok(vec![Some(sequence); bounds.len()]);
    }
    let local: Vec<f32> = bounds
        .iter()
        .map(|range| {
            groups[range.clone()]
                .iter()
                .flat_map(|(_, group)| &group.draws)
                .flat_map(|draw| &draw.turns)
                .filter(|turn| objective.keeps(turn.truncated))
                .map(|turn| turn.completion.tokens.len())
                .sum::<usize>() as f32
        })
        .collect();
    let global = summed(session.optimizer, local, "counting the tokens of a rollout batch's mini-batches")?;
    Ok(global
        .into_iter()
        .map(|tokens| {
            (tokens > 0.0).then_some(match objective.aggregate {
                Aggregate::Sequence => sequence,
                Aggregate::Token => f64::from(tokens),
            })
        })
        .collect())
}

/// `values` summed over the data-parallel ranks, the same on every rank;
/// `values` itself on one process. Every rank calls it at the same point.
fn summed(optimizer: &AdamW, values: Vec<f32>, phase: &str) -> Result<Vec<f32>> {
    let length = values.len();
    let buffer = Tensor::from_vec(values, length, &Device::Cpu)?;
    Ok(optimizer.world.all_reduce_sum(buffer, Ranks::Data, phase)?.to_vec1::<f32>()?)
}

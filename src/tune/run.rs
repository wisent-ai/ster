//! The steps every objective's training loop takes the same way: starting the
//! optimizer, from the checkpoint `--resume` names when it names one; taking
//! this rank's shard of each step when the run is shared by several ranks;
//! setting each step's learning rate from the run's schedule; and writing a
//! checkpoint after a step when one is due. What a step's loss is, the order
//! the data is taken in and what a run reports stay each objective's own.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

use wisent_errors::Fallible as Result;
use candle_nn::{ParamsAdamW, VarMap};
use dane::{ToData, FromData};
use dane::Value;

use super::batch::Step;
use super::checkpoint::{Durable, Position, optimizer::AdamW};
use super::schedule;
use crate::distributed::{Held, Whole, assemble};

/// `fingerprint` with what the ranks add to it: the world size of a run
/// shared by several ranks, whether the run trains every base weight, and
/// how it splits and shards them. A single-process adapter run adds
/// nothing, so its checkpoints resume exactly as the ones written before
/// ranks existed.
fn fingerprinted<'a>(durable: &Durable, fingerprint: &'a BTreeMap<String, Value>) -> Cow<'a, BTreeMap<String, Value>> {
    let world = &durable.world;
    let standard = durable.adam == super::checkpoint::AdamSettings::STANDARD;
    if world.is_single() && !durable.full && standard {
        return Cow::Borrowed(fingerprint);
    }
    let mut extended = fingerprint.clone();
    // Only settings other than the standard ones are stated, so a run that
    // names none resumes the checkpoints written before they were flags.
    if !standard {
        extended.insert("adam".to_owned(), durable.adam.value());
    }
    if world.is_single() && !durable.full {
        return Cow::Owned(extended);
    }
    if !world.is_single() {
        extended.insert("world_size".to_owned(), Value::from(world.size()));
    }
    if durable.full {
        extended.insert("full".to_owned(), Value::from(true));
    }
    let tensor = world.mesh().tensor;
    if tensor > 1 {
        extended.insert("tensor_parallel".to_owned(), Value::from(tensor));
    }
    if world.shards_parameters() {
        extended.insert("shard_parameters".to_owned(), Value::from(true));
    }
    Cow::Owned(extended)
}

/// The optimizer over `varmap` at `learning_rate`, clipping each step's
/// whole gradient to `max_grad_norm` when the operator declared one, shared
/// by the ranks `durable` names, where the run stands when `durable`
/// resumes one, and the running report `subject` keeps: the checkpoint's
/// when the run is resumed, an empty one otherwise. A checkpoint of a run
/// whose fingerprint is not `fingerprint` is refused.
pub(crate) fn start<R: FromData + Default>(
    varmap: &VarMap,
    learning_rate: f64,
    max_grad_norm: Option<f64>,
    durable: &Durable,
    fingerprint: &BTreeMap<String, Value>,
    subject: &str,
) -> Result<(AdamW, Option<Position>, R)> {
    let mut optimizer = AdamW::over(
        varmap,
        ParamsAdamW {
            lr: learning_rate,
            beta1: durable.adam.beta1,
            beta2: durable.adam.beta2,
            eps: durable.adam.epsilon,
            weight_decay: durable.adam.weight_decay,
        },
        max_grad_norm,
        &durable.world,
        durable.full,
    )?;
    let resumed = durable.load(&mut optimizer, &fingerprinted(durable, fingerprint))?;
    let running = match &resumed {
        Some(position) => position.running(subject)?,
        None => R::default(),
    };
    Ok((optimizer, resumed, running))
}

/// This rank's shard of the planned step `plan`, cut into forwards of
/// `batch` units: the whole step on a single process.
pub(crate) fn shard(optimizer: &AdamW, plan: &Step, batch: usize) -> Step {
    let slots: Vec<usize> = plan.forwards.iter().flatten().copied().collect();
    let shard = optimizer.world.shard(&slots);
    Step {
        units: shard.len(),
        forwards: shard.chunks(batch.max(1)).map(<[usize]>::to_vec).collect(),
    }
}

/// This rank's shard of a step's `slots`, taken one at a time: the whole
/// step on a single process.
pub(crate) fn shard_slots(optimizer: &AdamW, slots: &[usize]) -> Vec<usize> {
    optimizer.world.shard(slots)
}

/// Sets the learning rate of the step `optimizer` is about to take from the
/// schedule of a run of `total` steps at `base`, `warmup` of them warming up.
pub(crate) fn schedule_step(optimizer: &mut AdamW, base: f64, total: usize, warmup: usize) {
    optimizer.set_learning_rate(schedule(base, optimizer.rates.len(), total, warmup));
}

/// Every trained tensor and both its moments whole on the rank that writes,
/// keyed as a checkpoint stores them; `None` on every other rank.
fn whole_state(optimizer: &AdamW, phase: &str) -> Result<Option<HashMap<String, candle_core::Tensor>>> {
    let held: Vec<Held> = optimizer
        .tracked
        .iter()
        .map(|(name, tracked)| Held {
            name,
            var: tracked.var.as_tensor(),
            moments: tracked.moments.as_ref().map(|moments| (moments.first.as_tensor(), moments.second.as_tensor())),
            owner: tracked.owner,
        })
        .collect();
    let Some(wholes) = assemble(&optimizer.world, &held, true, phase)? else {
        return Ok(None);
    };
    let mut tensors = HashMap::new();
    for (name, Whole { var, moments }) in wholes {
        tensors.insert(format!("var/{name}"), var);
        if let Some((first, second)) = moments {
            tensors.insert(format!("first/{name}"), first);
            tensors.insert(format!("second/{name}"), second);
        }
    }
    Ok(Some(tensors))
}

/// Writes the checkpoint of the step `optimizer` has just taken, `within`
/// steps into pass `pass` and with `running` as the objective's running
/// report, when `durable` says one is due after it, and adds that step to
/// `checkpoints`. Every rank calls it: a checkpoint is put together whole on
/// rank 0 from every rank's pieces, or written by every rank in part.
pub(crate) fn keep(
    durable: &Durable,
    optimizer: &AdamW,
    fingerprint: &BTreeMap<String, Value>,
    pass: usize,
    within: usize,
    running: &impl ToData,
    checkpoints: &mut Vec<usize>,
) -> Result<()> {
    let step = optimizer.rates.len();
    if !durable.due(step) {
        return Ok(());
    }
    checkpoints.push(step);
    let position = Position {
        pass,
        step,
        within,
        running: crate::json::value(running),
    };
    let fingerprint = fingerprinted(durable, fingerprint);
    if durable.sharded_checkpoint {
        return durable.save_sharded(optimizer, &fingerprint, &position);
    }
    let phase = format!("gathering the checkpoint of step {step} onto rank 0");
    match whole_state(optimizer, &phase)? {
        Some(tensors) => durable.save(&tensors, &optimizer.rates, &fingerprint, &position),
        None => Ok(()),
    }
}

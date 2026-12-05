//! The optimizer every objective steps: AdamW exactly as candle-nn 0.11
//! computes it (Loshchilov and Hutter's decoupled weight decay with Adam's
//! bias correction, over candle's own `ParamsAdamW`), owned here so that its
//! moments and its steps can be written to a checkpoint and read back.
//! candle's AdamW keeps both private, and a run resumed with fresh moments is
//! not the run that was stopped: its next steps would be larger than the
//! ones the uninterrupted run takes.
//!
//! A run shared by several data-parallel ranks averages each step's
//! gradients across them before it clips and steps; a full-parameter one
//! steps on each rank only the whole tensors whose moments it owns and
//! shares them after, and the shards of projections each rank alone stores
//! (src/distributed).

use std::collections::BTreeMap;
use std::sync::PoisonError;

use wisent_errors::Fallible as Result;
use tensory::{Tensor, Var, backprop::GradStore};
use neurony::{ParamsAdamW, VarMap};

use crate::distributed::{self, Group, Owned, World};
use crate::failures::{
    amend, refuse, tensor,
    tune::run::{GRADIENT_NOT_FINITE, STEP_EMPTY, unallocatable},
};

mod clip;
mod settings;
pub use settings::AdamSettings;

/// The two running moments AdamW keeps for one trained tensor.
pub(crate) struct Moments {
    pub first: Var,
    pub second: Var,
}

/// One trained tensor, the data-parallel rank that owns its moments, the
/// moments when this rank holds them, and its index in the shard service
/// when it is this rank's shard of a projection: every rank holds every
/// tensor's moments, unless a full-parameter run shards them.
pub(crate) struct Tracked {
    pub var: Var,
    pub owner: usize,
    pub moments: Option<Moments>,
    pub shard: Option<usize>,
}

pub(crate) struct AdamW {
    /// Keyed by the name the run's `VarMap` gives the tensor, so a checkpoint
    /// names each moment by the tensor it belongs to.
    pub(crate) tracked: BTreeMap<String, Tracked>,
    /// The learning rate of every step taken, in order: the run's schedule as
    /// it was applied, and its length is the `t` of the bias correction.
    pub(crate) rates: Vec<f64>,
    params: ParamsAdamW,
    /// The largest L2 norm one step's whole gradient keeps, as the operator
    /// declared it with `--max-grad-norm`; `None` steps it unclipped.
    max_grad_norm: Option<f64>,
    /// The ranks the run is shared by; a single process trains alone.
    pub(crate) world: World,
    /// Whether each data-parallel rank holds only the moments of the whole
    /// tensors it owns.
    pub(crate) sharded: bool,
}

impl AdamW {
    /// An optimizer over every floating-point tensor `varmap` holds, with
    /// both moments at zero and no step taken, as candle's starts, clipping
    /// each step's whole gradient to `max_grad_norm` when one is given, and
    /// shared by the ranks of `world`; a `full` run of several data-parallel
    /// ranks shards the moments among them.
    pub(crate) fn over(
        varmap: &VarMap,
        params: ParamsAdamW,
        max_grad_norm: Option<f64>,
        world: &World,
        full: bool,
    ) -> Result<Self> {
        // fallback: a poisoned lock only says another thread panicked holding it; the
        // map it guards is still whole, and nothing here writes to it.
        let named = varmap.data().lock().unwrap_or_else(PoisonError::into_inner);
        let floats: BTreeMap<&String, &Var> = named.iter().filter(|(_, var)| var.dtype().is_float()).collect();
        let (data, position) = (world.group_size(Group::Data), world.group_position(Group::Data));
        let sharded = full && data > 1;
        let shards: Vec<Option<usize>> = floats
            .keys()
            .map(|name| world.piece(name).and_then(|piece| piece.shard).map(|shard| shard.index))
            .collect();
        let sizes: Vec<usize> = floats
            .values()
            .zip(&shards)
            .filter(|(_, shard)| shard.is_none())
            .map(|(var, _)| var.elem_count())
            .collect();
        let mut owners = (if sharded { distributed::owners(&sizes, data) } else { vec![usize::default(); sizes.len()] }).into_iter();
        let mut tracked = BTreeMap::new();
        for ((name, var), shard) in floats.into_iter().zip(shards) {
            // A shard is its rank's alone, and so are its moments.
            let owner = match shard {
                Some(_) => position,
                None => owners.next().expect("one owner per whole tensor"),
            };
            let moment = || {
                Var::zeros(var.shape(), var.dtype(), var.device())
                    .map_err(|error| unallocatable(&format!("the AdamW moments of {name}"), var.dims(), error))
            };
            let moments = if !sharded || owner == position {
                Some(Moments { first: moment()?, second: moment()? })
            } else {
                None
            };
            tracked.insert(name.clone(), Tracked { var: var.clone(), owner, moments, shard });
        }
        Ok(Self { tracked, rates: Vec::new(), params, max_grad_norm, world: world.clone(), sharded })
    }

    pub(crate) fn set_learning_rate(&mut self, learning_rate: f64) {
        self.params.lr = learning_rate;
    }

    /// Every trained tensor as the collectives across ranks take them.
    pub(crate) fn owned(&self) -> Vec<Owned<'_>> {
        self.tracked
            .iter()
            .map(|(name, tracked)| Owned {
                name,
                var: &tracked.var,
                owner: tracked.owner,
                moments: tracked.moments.as_ref().map(|moments| (&moments.first, &moments.second)),
                shard: tracked.shard,
            })
            .collect()
    }

    /// Backpropagate the loss one step `summed` over `forwards` forwards
    /// holding `units` `unit`s, and take the step; refused as `step-empty`
    /// when the step summed no loss on any rank. A rank whose shard of the
    /// step held nothing still takes its part in the average, adding zeros.
    pub(crate) fn backward_summed(&mut self, summed: Option<Tensor>, forwards: usize, units: usize, unit: &str) -> Result<()> {
        let alone = self.world.group_size(Group::Data) == 1;
        if (summed.is_none() && alone) || !self.backward_step(summed.as_ref())? {
            return Err(refuse(
                &STEP_EMPTY,
                &[
                    ("step", &(self.rates.len() + 1).to_string()),
                    ("forwards", &forwards.to_string()),
                    ("units", &units.to_string()),
                    ("unit", unit),
                    ("tensors", &self.tracked.len().to_string()),
                ],
            ));
        }
        Ok(())
    }

    /// Backpropagate `loss`, average its gradient across the ranks, clip it
    /// when the run declared a bound, and take one step; `false`, with no
    /// step taken, when no rank summed a loss.
    fn backward_step(&mut self, loss: Option<&Tensor>) -> Result<bool> {
        // The step's number before `step` records its rate.
        let number = self.rates.len() + 1;
        let computing = |this: &Self, error: tensory::Error| {
            let failed = tensor::computing(&Self::taking(number, "gradients and AdamW update"), error);
            this.amended(failed, number)
        };
        let Some(grads) = self.gradients(loss)? else {
            return Ok(false);
        };
        let factor = match self.max_grad_norm {
            None => None,
            Some(max) => {
                let phase = Self::taking(number, "measuring the whole gradient across ranks");
                let norm = self.whole_norm(&grads, &phase).map_err(|error| self.amended(tensor::within(error, &phase), number))?;
                if !norm.is_finite() {
                    let (step, max, norm) = (number.to_string(), max.to_string(), norm.to_string());
                    let (tensors, rate) = (self.tracked.len().to_string(), self.params.lr.to_string());
                    let values: [(&str, &str); 5] = [("step", &step), ("max", &max), ("norm", &norm), ("tensors", &tensors), ("rate", &rate)];
                    return Err(refuse(&GRADIENT_NOT_FINITE, &values));
                }
                clip::clip_factor(norm, max)
            }
        };
        self.step(&grads, factor).map_err(|error| computing(self, error))?;
        if self.sharded {
            let phase = Self::taking(number, "sharing the updated weights across ranks");
            distributed::share_owned(&self.world, &self.owned(), &phase)
                .map_err(|error| self.amended(tensor::within(error, &phase), number))?;
        }
        if self.tracked.values().any(|tracked| tracked.shard.is_some()) {
            // No rank fetches a shard for the next step before its rank wrote it.
            let phase = Self::taking(number, "waiting for every rank's updated shards");
            self.world.barrier(Group::Data, &phase).map_err(|error| self.amended(error, number))?;
        }
        Ok(true)
    }

    /// The gradient of the step whose loss on this rank is `loss`, averaged
    /// across the data-parallel ranks; `None` when no rank summed a loss.
    ///
    /// Each rank's loss is its shard's part of the step's loss over the
    /// constant every unit is divided by; times the number of data-parallel
    /// groups it is the estimate of the whole step's loss its shard makes, so
    /// the mean of the ranks' gradients is the gradient of the whole step.
    pub(crate) fn gradients(&self, loss: Option<&Tensor>) -> Result<Option<GradStore>> {
        let number = self.rates.len() + 1;
        let data = self.world.group_size(Group::Data);
        let mut grads = match loss {
            Some(loss) if data == 1 => loss.backward(),
            Some(loss) => (loss * data as f64).and_then(|scaled| scaled.backward()),
            None => Ok(GradStore::default()),
        }
        .map_err(|error| {
            let failed = tensor::computing(&Self::taking(number, "gradients and AdamW update"), error);
            self.amended(failed, number)
        })?;
        let phase = Self::taking(number, "averaging the gradients across ranks");
        let amended = |error: wisent_errors::Fault| self.amended(tensor::within(error, &phase), number);
        let summed = if data == 1 {
            true
        } else {
            let whole: Vec<&Var> = self.tracked.values().filter(|tracked| tracked.shard.is_none()).map(|tracked| &tracked.var).collect();
            distributed::average(&self.world, &mut grads, &whole, loss.is_some(), &phase).map_err(amended)?
        };
        let shards: Vec<(&Var, usize)> =
            self.tracked.values().filter_map(|tracked| Some((&tracked.var, tracked.shard?))).collect();
        distributed::settle_shards(&self.world, &mut grads, &shards, &phase).map_err(amended)?;
        Ok(summed.then_some(grads))
    }

    /// The refusal of the step being taken when its forward pass or its loss
    /// fails on the device: `error` itself when a cause already declares
    /// it, otherwise the cause `ster.tensor` declares for its Candle error.
    pub(crate) fn failed(&self, error: wisent_errors::Fault) -> wisent_errors::Fault {
        let number = self.rates.len() + 1;
        let failed = tensor::within(error, &Self::taking(number, "forward pass and loss"));
        self.amended(failed, number)
    }

    /// The step a refusal names: `taking optimizer step 3 (forward pass and
    /// loss)`.
    fn taking(number: usize, phase: &str) -> String {
        format!("taking optimizer step {number} ({phase})")
    }

    /// `failed` with what the step was: its learning rate and how many
    /// tensors it trains, and that no earlier checkpoint was touched.
    fn amended(&self, failed: wisent_errors::Fault, number: usize) -> wisent_errors::Fault {
        amend(
            failed,
            format!(
                "step {number} at learning rate {} over {} trained tensors; the run's earlier checkpoints are left as they were",
                self.params.lr,
                self.tracked.len()
            ),
        )
    }

    /// One AdamW step, every gradient multiplied by `factor` first when the
    /// whole gradient was past `--max-grad-norm`. `1 - b^t` is written
    /// `-expm1(t ln b)`, which is the same quantity computed without
    /// cancellation, and `1 - b` likewise.
    fn step(&mut self, grads: &GradStore, factor: Option<f64>) -> tensory::Result<()> {
        let ParamsAdamW { lr, beta1, beta2, eps, weight_decay } = self.params;
        self.rates.push(lr);
        let elapsed = self.rates.len() as f64;
        let complement = |beta: f64| -beta.ln().exp_m1();
        let corrected = |beta: f64| -(beta.ln() * elapsed).exp_m1();
        let (keep1, keep2) = (complement(beta1), complement(beta2));
        let (scale_m, scale_v) = (corrected(beta1).recip(), corrected(beta2).recip());
        for Tracked { var, moments, .. } in self.tracked.values() {
            // A tensor another rank owns is stepped there and shared after.
            let Some(Moments { first, second }) = moments else {
                continue;
            };
            let Some(gradient) = grads.get(var) else {
                continue;
            };
            let clipped;
            let gradient = match factor {
                Some(factor) => {
                    clipped = (gradient * factor)?;
                    &clipped
                }
                None => gradient,
            };
            let next_first = ((first.as_tensor() * beta1)? + (gradient * keep1)?)?;
            let next_second = ((second.as_tensor() * beta2)? + (gradient.sqr()? * keep2)?)?;
            let first_hat = (&next_first * scale_m)?;
            let second_hat = (&next_second * scale_v)?;
            let decayed = (var.as_tensor() - (var.as_tensor() * (lr * weight_decay))?)?;
            let adjusted = (first_hat / (second_hat.sqrt()? + eps)?)?;
            let next = (decayed - (adjusted * lr)?)?;
            first.set(&next_first)?;
            second.set(&next_second)?;
            var.set(&next)?;
        }
        Ok(())
    }
}

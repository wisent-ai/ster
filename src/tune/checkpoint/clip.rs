//! Clipping one step's whole gradient to the norm the operator declared with
//! `--max-grad-norm`, before AdamW reads it — what PyTorch's
//! `clip_grad_norm_` does inside Transformers' `Trainer` and TRL's trainers:
//! the gradients of every trained tensor are one vector, its L2 norm is
//! taken, and when it exceeds the bound every gradient is scaled by the same
//! factor, so the step keeps its direction and loses only its length.
//!
//! Across ranks the vector is every whole tensor once: a tensor every rank
//! holds alike counts once, each tensor-parallel rank's slice once, and
//! each data-parallel rank's shard once.

use wisent_errors::Fallible as Result;
use candle_core::{Device, Tensor, Var, backprop::GradStore};

use super::optimizer::AdamW;
use crate::distributed::Group;

impl AdamW {
    /// The L2 norm of the whole step's gradient `grads`, over every rank.
    pub(super) fn whole_norm(&self, grads: &GradStore, phase: &str) -> Result<f64> {
        let world = &self.world;
        let (mut whole, mut sliced, mut sharded) = (Vec::new(), Vec::new(), Vec::new());
        for (name, tracked) in &self.tracked {
            match world.piece(name) {
                Some(piece) if piece.shard.is_some() => sharded.push(&tracked.var),
                Some(_) => sliced.push(&tracked.var),
                None => whole.push(&tracked.var),
            }
        }
        let own = gradient_norm(grads, whole.into_iter())?;
        let slices = gradient_norm(grads, sliced.into_iter())?;
        let shards = gradient_norm(grads, sharded.into_iter())?;
        // Each rank's norm is gathered rather than its square summed, so a
        // norm whose square would overflow f32 travels finite.
        let combined = |norm: f64, group: Group| -> Result<f64> {
            let size = world.group_size(group);
            let own = Tensor::new(&[norm as f32], &Device::Cpu)?;
            let all = world.all_gather(own, &vec![1; size], group, phase)?.to_vec1::<f32>()?;
            Ok(all.iter().map(|norm| f64::from(*norm).powi(2)).sum::<f64>().sqrt())
        };
        let slices = combined(slices, Group::Tensor)?;
        let shards = combined(shards, Group::World)?;
        Ok((own.powi(2) + slices.powi(2) + shards.powi(2)).sqrt())
    }
}

/// The L2 norm of the gradients `grads` holds for `vars`, taken over all of
/// them as one vector. A var with no gradient adds nothing.
///
/// Each tensor's sum of squares is taken of the tensor divided by its own
/// largest magnitude and scaled back in f64, so a gradient whose squares
/// would overflow f32 still has a finite norm when its entries are finite;
/// a non-finite entry makes the norm non-finite, which the caller refuses.
pub(crate) fn gradient_norm<'a>(
    grads: &GradStore,
    vars: impl Iterator<Item = &'a Var>,
) -> candle_core::Result<f64> {
    let mut squares = 0f64;
    for var in vars {
        let Some(gradient) = grads.get(var) else {
            continue;
        };
        let gradient = gradient.to_dtype(candle_core::DType::F32)?;
        let peak = f64::from(gradient.abs()?.max_all()?.to_scalar::<f32>()?);
        if !peak.is_finite() {
            return Ok(peak);
        }
        if peak > 0.0 {
            let unit = f64::from((gradient / peak)?.sqr()?.sum_all()?.to_scalar::<f32>()?);
            squares += unit * peak * peak;
        }
    }
    Ok(squares.sqrt())
}

/// The factor every gradient is multiplied by to bring a whole gradient of
/// `norm` down to `max`, or `None` when it is already within: PyTorch clamps
/// its clip coefficient at one, so a gradient under the bound is stepped
/// exactly as it is.
pub(crate) fn clip_factor(norm: f64, max: f64) -> Option<f64> {
    (norm > max).then(|| max / norm)
}

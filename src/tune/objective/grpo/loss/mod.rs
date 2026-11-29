//! The per-token objective of one assistant turn, and the rounds that step
//! on a rollout batch.
//!
//! Every tensor here is one turn's completion tokens, scored at the
//! sampling temperature. A token's objective is
//!
//! ```text
//! w_t * min(r_t * A, clip(r_t, 1 - low, 1 + high) * A) - beta * k3_t
//! ```
//!
//! * `r_t` is `pi_theta / pi_old` per token (`--ratio token`), or the
//!   turn's length-normalised sequence ratio `exp(mean(log pi_theta - log
//!   pi_old))` carried by every token with the gradient of its own
//!   log-probability (`--ratio sequence`, GSPO, arXiv:2507.18071). `pi_old`
//!   is the trainer's log-probability of the weights that sampled the turn:
//!   with one step per rollout batch, the policy's own value, detached; with
//!   more, held from a forward pass before the batch's first step.
//! * The clip is PPO's (arXiv:1707.06347) with a separate upper bound, DAPO's
//!   clip-higher (arXiv:2503.14476). A token whose ratio is past the bound
//!   on the side its advantage pushes keeps the bound's value and no
//!   gradient, which is what the `min` does; without a clip the term is
//!   `r_t * A`.
//! * `w_t` is the truncated importance weight `min(pi_old / pi_sampler, C)`
//!   between the trainer's log-probabilities and the ones the engine
//!   recorded as it sampled (`--tis-cap C`; Yao et al. 2025, "Your
//!   efficient RL framework secretly brings you off-policy RL training"),
//!   constant; without a cap it is one and not computed.
//! * `k3_t` is `exp(d) - d - 1` for `d = log pi_ref - log pi_theta`.
//!
//! Left at its defaults this is the objective the loop always had,
//! `exp(logp - logp.detach()) * A - beta * k3`, operation for operation.

mod check;
mod options;
mod round;

use wisent_errors::Fallible as Result;
use candle_core::Tensor;

pub use options::{AdvantageScale, Aggregate, Clip, Objective, Ratio, Resample};
pub(super) use round::{Session, iteration};

/// The log-probabilities one turn is scored with, each over its completion
/// tokens at the sampling temperature.
pub(super) struct Scored<'a> {
    /// The policy's, on this step's tape.
    pub(super) policy: &'a Tensor,
    /// The trainer's at the weights that sampled the turn, detached; `None`
    /// when those are the weights being stepped, so it is `policy`'s value.
    pub(super) old: Option<&'a Tensor>,
    /// The engine's, recorded as it drew each token.
    pub(super) sampled: &'a Tensor,
    /// The frozen reference's.
    pub(super) reference: &'a Tensor,
}

/// One turn's contribution.
pub(super) struct Terms {
    /// The objective of each token, to be maximised, on the tape.
    pub(super) objective: Tensor,
    /// The mean k3 over the turn's tokens, for the report.
    pub(super) kl: f64,
}

/// The per-token objective of one turn whose conversation's advantage is
/// `advantage`, the KL weighted by `beta`.
pub(super) fn turn(scored: &Scored<'_>, advantage: f64, beta: f64, objective: &Objective) -> Result<Terms> {
    let policy = scored.policy;
    let old = match scored.old {
        Some(old) => old.clone(),
        None => policy.detach(),
    };
    let ratio = ratio(policy, &old, objective.ratio)?;
    let gain = match objective.active_clip() {
        Some(clip) => clipped(&ratio, advantage, clip)?,
        None => (ratio * advantage)?,
    };
    let gain = match objective.tis_cap {
        Some(cap) => (gain * truncated_weight(&old, scored.sampled, cap)?)?,
        None => gain,
    };
    // k3: exp(d) - d - 1 with d = log pi_ref - log pi_theta, both at the
    // sampling temperature. Non-negative for every sample and, the tokens
    // being drawn from pi_theta itself, unbiased for the divergence, where
    // the naive -d is neither.
    let divergence = (scored.reference - policy)?;
    let penalty = ((divergence.exp()? - &divergence)? - 1.0)?;
    let kl = penalty.mean_all()?.to_scalar::<f32>()? as f64;
    Ok(Terms {
        objective: (gain - (penalty * beta)?)?,
        kl,
    })
}

/// One conversation's part of its group's loss, from the token objectives
/// of the turns it keeps; `None` when it keeps none. Under
/// `Aggregate::Sequence`, each turn's mean over its tokens, then over the
/// turns, so a long turn does not outvote a short one on length alone,
/// negated and divided by the group's `draws`; under `Aggregate::Token`,
/// every token summed and negated, so it does, as DAPO's token-level loss
/// means it to, the round dividing by the mini-batch's token count.
pub(super) fn conversation(objectives: &[Tensor], draws: usize, aggregate: Aggregate) -> Result<Option<Tensor>> {
    let mut summed: Option<Tensor> = None;
    for objective in objectives {
        let part = match aggregate {
            Aggregate::Sequence => (objective.mean_all()? / objectives.len() as f64)?,
            Aggregate::Token => objective.sum_all()?,
        };
        summed = Some(match summed {
            Some(total) => (total + part)?,
            None => part,
        });
    }
    let Some(summed) = summed else { return Ok(None) };
    Ok(Some(match aggregate {
        Aggregate::Sequence => (summed.neg()? / draws as f64)?,
        Aggregate::Token => summed.neg()?,
    }))
}

/// Each token's ratio against `old`: its own (`Ratio::Token`), or the
/// turn's sequence ratio in value with the gradient of the token's own
/// log-probability times it (`Ratio::Sequence`), so that averaging over
/// the turn's tokens differentiates to GSPO's `s * mean(grad log pi)`.
pub(super) fn ratio(policy: &Tensor, old: &Tensor, kind: Ratio) -> Result<Tensor> {
    Ok(match kind {
        Ratio::Token => (policy - old)?.exp()?,
        Ratio::Sequence => {
            let sequence = (policy - old)?.mean_all()?.exp()?.detach();
            (policy - policy.detach())?.exp()?.broadcast_mul(&sequence)?
        }
    })
}

/// `min(r * A, clip(r) * A)` per token: where the ratio is past the bound
/// on the side the advantage pushes, the bound's value with no gradient;
/// elsewhere `r * A`. A tie keeps the whole gradient rather than the half
/// Candle's `minimum` would split it into.
pub(super) fn clipped(ratio: &Tensor, advantage: f64, clip: Clip) -> Result<Tensor> {
    let gain = (ratio * advantage)?;
    let value = ratio.detach();
    let (low, high) = clip.bounds();
    let pinned = if advantage > 0.0 {
        value.gt(high)?
    } else if advantage < 0.0 {
        value.lt(low)?
    } else {
        return Ok(gain);
    };
    let bound = (value.clamp(low, high)? * advantage)?;
    Ok(pinned.where_cond(&bound, &gain)?)
}

/// `min(exp(old - sampled), cap)` per token, constant: how much likelier
/// the trainer finds each token than the engine that drew it did, truncated.
pub(super) fn truncated_weight(old: &Tensor, sampled: &Tensor, cap: f64) -> Result<Tensor> {
    let sampled = sampled.to_dtype(old.dtype())?;
    Ok((old.detach() - sampled)?.exp()?.minimum(cap)?.detach())
}

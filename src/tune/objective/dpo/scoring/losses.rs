//! The losses a preference step's log-ratios are fed into: DPO's, IPO's and
//! SimPO's on the margin, KTO's and ORPO's on each side.

use super::*;

/// The scalar the margin of log-ratios (or, for SimPO, of mean
/// log-probabilities) is fed into.
pub(super) fn preference_loss(margin: &Tensor, options: Preference) -> Result<Tensor> {
    Ok(match options.loss {
        // -log sigmoid(beta * margin), written as the softplus that does not
        // overflow when the policy is already confident.
        DpoLoss::Dpo => softplus(&(margin * -options.beta)?)?,
        // Equation 17 of the IPO paper: a squared error against the fixed
        // target 1 / (2 * beta) rather than a sigmoid, which is what stops the
        // objective from being satisfied by driving the margin to infinity.
        DpoLoss::Ipo => (margin - 1.0 / (2.0 * options.beta))?.sqr()?,
        // Equation 6 of the SimPO paper: -log σ(β · margin − γ), the margin
        // of mean log-probabilities with no reference.
        DpoLoss::Simpo => {
            // fallback: no gamma is a target margin of 0
            let gamma = options.settings.gamma.unwrap_or_default();
            softplus(&((margin * options.beta)? - gamma)?.neg()?)?
        }
        // KTO and ORPO read each side, not only their difference.
        DpoLoss::Kto | DpoLoss::Orpo => {
            unreachable!("step_loss scores KTO and ORPO from each side")
        }
    })
}

/// KTO's loss on one pair (equation 8 of the KTO paper): the chosen side
/// as a desirable example and the rejected side as an undesirable one, each
/// against the reference point `z`, the pair's mean log-ratio clamped at
/// zero and held constant so no gradient flows through it.
pub(super) fn kto_loss(chosen: &Tensor, rejected: &Tensor, options: Preference) -> Result<Tensor> {
    let mean = (f64::from(chosen.to_scalar::<f32>()?) + f64::from(rejected.to_scalar::<f32>()?)) / 2.0;
    let point = mean.max(0.0);
    // fallback: no desirable or undesirable weight is 1, as KTO weighs both by default
    let desirable = options.settings.desirable_weight.unwrap_or(1.0);
    let undesirable = options.settings.undesirable_weight.unwrap_or(1.0);
    // 1 − σ(x) = σ(−x)
    let gained = sigmoid(&((chosen - point)? * -options.beta)?)?;
    let lost = sigmoid(&((rejected - point)? * options.beta)?)?;
    Ok(((gained * desirable)? + (lost * undesirable)?)?)
}

/// ORPO's loss on one pair (equation 6 of the ORPO paper): the chosen
/// side's mean negative log-likelihood, plus `lambda` times `-log σ` of the
/// log odds ratio, the odds of each side's mean per-token probability `p`
/// being `p / (1 − p)`.
pub(super) fn orpo_loss(chosen: &Tensor, rejected: &Tensor, options: Preference) -> Result<Tensor> {
    // fallback: no lambda weighs the odds-ratio term 0
    let lambda = options.settings.lambda.unwrap_or_default();
    // log odds = log p − log(1 − p), with log p the mean log-probability.
    let log_odds = |mean: &Tensor| -> Result<Tensor> {
        let complement = ((mean.exp()? * -1.0)? + 1.0)?.log()?;
        Ok((mean - complement)?)
    };
    let ratio = (log_odds(chosen)? - log_odds(rejected)?)?;
    let odds_loss = softplus(&ratio.neg()?)?;
    Ok((chosen.neg()? + (odds_loss * lambda)?)?)
}

/// σ(x), composed so it has a backward pass.
fn sigmoid(value: &Tensor) -> Result<Tensor> {
    Ok((value.neg()?.exp()? + 1.0)?.recip()?)
}

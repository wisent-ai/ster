//! What a strength does to text it should leave alone: the neutral prompts
//! continued by the unsteered model, and how far steering moves those
//! continuations.

use super::*;

/// One neutral prompt and its unsteered greedy continuation: every id, and
/// where the continuation starts.
pub(super) struct Continued {
    ids: Vec<u32>,
    boundary: usize,
    /// The unsteered model's log-probabilities at every position that
    /// predicts a continuation token, `[tokens, vocab]`.
    unsteered: Tensor,
}

impl Continued {
    /// How many tokens the unsteered model added after the prompt.
    pub(super) fn continuation_tokens(&self) -> usize {
        self.ids.len() - self.boundary
    }
}

/// Every neutral prompt continued greedily by the unsteered model, with the
/// distributions it drew from; prompts the model ended at once are dropped,
/// and refused when that leaves none.
pub(super) fn continuations(runtime: &Runtime, neutral: &Neutral) -> Result<Vec<Continued>> {
    let mut continued = Vec::with_capacity(neutral.prompts.len());
    for (index, prompt) in neutral.prompts.iter().enumerate() {
        workflow::progress(format!(
            "continuing neutral prompt {} of {} by {} tokens",
            index + 1,
            neutral.prompts.len(),
            neutral.tokens
        ));
        let tokens = runtime.encode_prompt(prompt)?;
        // Greedy: a temperature of zero draws the most likely token, and
        // reads no seed.
        let completion = runtime.sample_planned(
            tokens,
            None,
            None,
            None,
            GenerationOptions {
                max_new_tokens: neutral.tokens,
                temperature: 0.0,
                top_p: None,
                seed: Default::default(),
                shaping: crate::runtime::Shaping::NONE,
            },
        )?;
        if completion.tokens.is_empty() {
            continue;
        }
        let boundary = completion.prompt.len();
        let mut ids = completion.prompt;
        ids.extend(completion.tokens);
        let logits = runtime.forward_scored_rows(&[&ids], Route::Base)?;
        let unsteered = predicting(&logits, boundary, ids.len())?;
        continued.push(Continued { ids, boundary, unsteered });
    }
    if continued.is_empty() {
        return Err(refuse(&NEUTRAL_NOTHING, &[("prompts", &neutral.prompts.len().to_string())]));
    }
    Ok(continued)
}

/// The log-probabilities `[length - boundary, vocab]` at the positions of
/// `logits` (`[1, length, vocab]`) that predict tokens `boundary..length`.
fn predicting(logits: &Tensor, boundary: usize, length: usize) -> Result<Tensor> {
    let rows = logits.i(0)?.narrow(0, boundary - 1, length - boundary)?.to_dtype(DType::F32)?;
    Ok(log_softmax(&rows, D::Minus1)?)
}

/// Mean over every continuation position of KL(steered ‖ unsteered), and
/// the mean NLL of the continuation tokens under `steering` minus without.
pub(super) fn divergence(runtime: &Runtime, continued: &[Continued], steering: &SteeringPlan) -> Result<(f64, f64)> {
    let mut kl_sum = 0f64;
    let mut nll_delta_sum = 0f64;
    let mut positions = 0usize;
    for sequence in continued {
        let logits = runtime.forward_steered_scored_rows(&[&sequence.ids], steering)?;
        let steered = predicting(&logits, sequence.boundary, sequence.ids.len())?;
        // KL(p ‖ q) = Σ p (log p − log q), per position.
        let per_position = (steered.exp()? * (&steered - &sequence.unsteered)?)?.sum(D::Minus1)?;
        kl_sum += per_position.to_vec1::<f32>()?.iter().map(|value| f64::from(*value)).sum::<f64>();
        let targets = &sequence.ids[sequence.boundary..];
        let index = Tensor::new(targets, steered.device())?.unsqueeze(1)?;
        let steered_target = steered.gather(&index, 1)?.squeeze(1)?.to_vec1::<f32>()?;
        let unsteered_target = sequence.unsteered.gather(&index, 1)?.squeeze(1)?.to_vec1::<f32>()?;
        nll_delta_sum += steered_target
            .iter()
            .zip(&unsteered_target)
            .map(|(steered, unsteered)| f64::from(*unsteered) - f64::from(*steered))
            .sum::<f64>();
        positions += targets.len();
    }
    let count = positions as f64;
    Ok((kl_sum / count, nll_delta_sum / count))
}

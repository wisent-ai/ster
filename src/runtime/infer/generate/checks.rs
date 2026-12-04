//! What a continuation is refused for before it is sampled: no tokens to
//! draw, a temperature past f32's range, a bias on a token the vocabulary
//! lacks, a prompt that fills the context.

use super::*;

impl Runtime {
    /// The sampler `options` describe, seeded with their seed, for a
    /// continuation of `prompt`; refused when it would draw nothing, its
    /// temperature cannot scale an f32 logit, or a shaping setting is out
    /// of its range. Every sampling path, one row or many, builds its
    /// sampler here.
    pub(in crate::runtime::infer) fn sampler(&self, prompt: &[u32], options: GenerationOptions) -> Result<Sampler> {
        if options.max_new_tokens == 0 {
            return Err(refuse(
                &NEW_TOKENS_NONE,
                &[
                    ("tokens", &options.max_new_tokens.to_string()),
                    ("prompt", &prompt.len().to_string()),
                    ("model", &self.model_id),
                ],
            ));
        }
        self.check_temperature(options.temperature)?;
        check_shaping(&options.shaping)?;
        Ok(Sampler::new(prompt, options.seed, options.temperature, options.top_p, options.shaping))
    }

    /// Refuses a logit bias on a token this model's vocabulary does not hold.
    pub fn check_bias(&self, bias: &LogitBias) -> Result<()> {
        let vocabulary = self.vocab_size();
        match bias.iter().find(|(token, _)| **token as usize >= vocabulary) {
            Some((token, value)) => Err(refuse(
                &BIAS_TOKEN_PAST,
                &[
                    ("token", &token.to_string()),
                    ("bias", &value.to_string()),
                    ("last", &vocabulary.saturating_sub(1).to_string()),
                    ("vocabulary", &vocabulary.to_string()),
                ],
            )),
            None => Ok(()),
        }
    }

    /// Refuses a `temperature` whose reciprocal is past f32's range, which
    /// no logit can be divided by; zero and below are the most likely token,
    /// and divide nothing.
    pub(in crate::runtime::infer) fn check_temperature(&self, temperature: f64) -> Result<()> {
        if temperature > 0.0 || temperature.is_nan() {
            // Candle divides the logits by the temperature as a multiplication
            // by 1/temperature cast to the logits' f32: past f32's range that
            // factor is infinite, and every logit with it.
            let scale = 1.0 / temperature;
            let largest = f64::from(f32::MAX);
            if scale.is_nan() || scale > largest {
                return Err(refuse(
                    &TEMPERATURE_UNSCALABLE,
                    &[
                        ("model", &self.model_id),
                        ("temperature", &format!("{temperature:e}")),
                        ("scale", &format!("{scale:e}")),
                        ("largest", &format!("{:e}", f32::MAX)),
                        ("least", &format!("{:e}", f32::MIN_POSITIVE)),
                    ],
                ));
            }
        }
        Ok(())
    }

    /// The positions the causal `model` holds, which a context of `prompt`
    /// tokens must leave room in for at least one sampled token.
    pub(in crate::runtime::infer) fn context_room(&self, model: &SteeringLlama, prompt: usize) -> Result<usize> {
        let context_length = model.config().max_position_embeddings;
        if prompt >= context_length {
            return Err(refuse(
                &PROMPT_TOO_LONG,
                &[
                    ("tokens", &prompt.to_string()),
                    ("context", &context_length.to_string()),
                ],
            ));
        }
        Ok(context_length)
    }
}

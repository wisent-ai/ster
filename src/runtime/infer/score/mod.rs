//! The log-probability a model gives each token of a sequence after the
//! tokens before it, at a temperature: what `ster serve`'s
//! `/v1/ster/score` answers a distributed RL trainer with.

use wisent_errors::Fallible as Result;
use candle_core::{D, DType, Tensor};
use candle_nn::ops::log_softmax;

use crate::model::Route;

use super::super::Runtime;

impl Runtime {
    /// The log-probability of each of `tokens[from..]` after the tokens
    /// before it: entry `j` is `log_softmax(logits / temperature)` at
    /// position `from + j - 1`, read at `tokens[from + j]`. One
    /// whole-sequence pass through the served weights, adapter and all.
    ///
    /// `from` is at least 1 and below `tokens.len()`, and every id is in the
    /// vocabulary: the caller checks both, as `ster serve` does before a
    /// request reaches the model. `temperature` is above zero, the scale
    /// the sampler divides by (`check_temperature` refuses one
    /// past f32's range); the engine's draw reads its log-probability the
    /// same way, so a sampled token scores what it was drawn with, but for
    /// the rounding of a whole-sequence pass against a cached decode.
    pub fn token_logprobs(&self, tokens: &[u32], from: usize, temperature: f64) -> Result<Vec<f32>> {
        self.check_temperature(temperature)?;
        let logits = self.forward_scored(tokens, Route::Adapted)?.squeeze(0)?.to_dtype(DType::F32)?;
        let read = tokens.len() - from;
        let scaled = (logits.narrow(0, from - 1, read)? / temperature)?;
        let logprobs = log_softmax(&scaled, D::Minus1)?;
        let targets = Tensor::new(&tokens[from..], &self.device)?.unsqueeze(1)?;
        Ok(logprobs.gather(&targets, 1)?.squeeze(1)?.to_vec1::<f32>()?)
    }
}

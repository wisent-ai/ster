//! The sampler every sampling path draws through: Candle's seeded
//! `LogitsProcessor` for the draw itself (argmax, the whole distribution,
//! top-k, top-p, or top-k then top-p), with the logits shaped first by what a
//! request asks beside the temperature — min-p, a repetition penalty over the
//! whole context, frequency and presence penalties over the tokens drawn so
//! far, and per-token biases.
//!
//! The shaping is the definitions the APIs operators know publish:
//! - repetition penalty (Keskar et al., arXiv 1909.05858, as Transformers'
//!   `RepetitionPenaltyLogitsProcessor` applies it): every token already in
//!   the context has a positive logit divided by the penalty and a negative
//!   one multiplied by it;
//! - frequency and presence penalties (OpenAI's): every drawn token's logit
//!   lowered by its count times the frequency penalty plus the presence
//!   penalty once;
//! - logit bias (OpenAI's): a number added to a token's logit;
//! - min-p (Nguyen et al., arXiv 2407.01082): a token whose probability at the
//!   temperature is below `min_p` times the most likely one's is dropped;
//! - a grammar ([`super::grammar`]): every token whose text would leave the
//!   answer outside it dropped, before min-p reads the most likely one.
//!
//! With nothing asked the logits reach the processor untouched, so a run
//! that names none of these draws exactly the tokens it drew before they
//! existed.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use candle_transformers::generation::{LogitsProcessor, Sampling};

use super::grammar::{Constraint, Grammar};

/// A request's per-token biases, keyed by token id.
pub type LogitBias = Arc<BTreeMap<u32, f32>>;

/// What shapes the logits beside the temperature and top-p.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shaping {
    /// Draw only from the `k` most likely tokens.
    pub top_k: Option<usize>,
    /// Drop every token less likely than this share of the most likely one.
    pub min_p: Option<f64>,
    /// Divide the positive logits of every token in the context by this,
    /// and multiply the negative ones; 1 changes nothing.
    pub repetition_penalty: Option<f32>,
    /// Lowered from a drawn token's logit once per time it was drawn.
    pub frequency_penalty: f32,
    /// Lowered from a drawn token's logit once it was drawn at all.
    pub presence_penalty: f32,
}

impl Shaping {
    /// Nothing shaped: the sampler draws from the temperature and top-p alone.
    pub const NONE: Self = Self {
        top_k: None,
        min_p: None,
        repetition_penalty: None,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
    };

    /// Whether this shaping changes the logits before the draw (top-k is the
    /// processor's own and changes none).
    fn reshapes(&self) -> bool {
        self.min_p.is_some()
            || self.repetition_penalty.is_some()
            || self.frequency_penalty != 0.0
            || self.presence_penalty != 0.0
    }
}

/// One continuation's sampler: its seeded draw, what shapes its logits, and
/// the tokens the shaping reads.
pub struct Sampler {
    processor: LogitsProcessor,
    shaping: Shaping,
    temperature: f64,
    bias: Option<LogitBias>,
    /// Every token of the context, the prompt's and the drawn ones, which a
    /// repetition penalty reads.
    context: Vec<u32>,
    /// How many times each token was drawn, which the frequency and presence
    /// penalties read.
    drawn: HashMap<u32, u32>,
    /// The grammar the continuation is held to, where it stands in it.
    constraint: Option<Constraint>,
}

impl Sampler {
    /// The sampler of a continuation of `prompt`, seeded with `seed`, at
    /// `temperature` (argmax at zero or below), with `top_p` and `shaping`.
    pub(super) fn new(prompt: &[u32], seed: u64, temperature: f64, top_p: Option<f64>, shaping: Shaping) -> Self {
        let sampling = if temperature <= 0.0 {
            Sampling::ArgMax
        } else {
            match (shaping.top_k, top_p) {
                (Some(k), Some(p)) => Sampling::TopKThenTopP { k, p, temperature },
                (Some(k), None) => Sampling::TopK { k, temperature },
                (None, Some(p)) => Sampling::TopP { p, temperature },
                (None, None) => Sampling::All { temperature },
            }
        };
        Self {
            processor: LogitsProcessor::from_sampling(seed, sampling),
            shaping,
            temperature,
            bias: None,
            context: if shaping.repetition_penalty.is_some() { prompt.to_vec() } else { Vec::new() },
            drawn: HashMap::new(),
            constraint: None,
        }
    }

    /// The same sampler adding `bias` to the logits it draws from.
    pub fn with_bias(mut self, bias: Option<LogitBias>) -> Self {
        self.bias = bias.filter(|bias| !bias.is_empty());
        self
    }

    /// The same sampler drawing only what `grammar` admits.
    pub fn with_grammar(mut self, grammar: Option<Arc<Grammar>>) -> Self {
        self.constraint = grammar.map(Constraint::new);
        self
    }

    /// `logits`, `[vocab]`, as this sampler draws from them: shaped by what
    /// it was asked, or untouched when it was asked nothing.
    pub fn shape(&self, logits: &Tensor) -> candle_core::Result<Tensor> {
        if !self.shaping.reshapes() && self.bias.is_none() && self.constraint.is_none() {
            return Ok(logits.clone());
        }
        let mut values = logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        if let Some(penalty) = self.shaping.repetition_penalty {
            let mut seen = self.context.clone();
            seen.sort_unstable();
            seen.dedup();
            for token in seen {
                if let Some(value) = values.get_mut(token as usize) {
                    *value = if *value < 0.0 { *value * penalty } else { *value / penalty };
                }
            }
        }
        for (token, count) in &self.drawn {
            if let Some(value) = values.get_mut(*token as usize) {
                *value -= *count as f32 * self.shaping.frequency_penalty + self.shaping.presence_penalty;
            }
        }
        if let Some(bias) = &self.bias {
            for (token, bias) in bias.iter() {
                if let Some(value) = values.get_mut(*token as usize) {
                    *value += bias;
                }
            }
        }
        if let Some(constraint) = &self.constraint {
            constraint.restrict(&mut values);
        }
        if let Some(min_p) = self.shaping.min_p.filter(|_| self.temperature > 0.0) {
            // p_i / p_max = exp((l_i - l_max) / T), so p_i < min_p · p_max
            // exactly when l_i < l_max + T · ln(min_p).
            let most = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let floor = most + (self.temperature * min_p.ln()) as f32;
            for value in values.iter_mut().filter(|value| **value < floor) {
                *value = f32::NEG_INFINITY;
            }
        }
        let count = values.len();
        Tensor::from_vec(values, count, &Device::Cpu)
    }

    /// Draws a token from `shaped`, logits this sampler's [`Sampler::shape`]
    /// gave, and counts it into what the shaping reads next.
    pub fn sample_shaped(&mut self, shaped: &Tensor) -> candle_core::Result<u32> {
        let token = self.processor.sample(shaped)?;
        if self.shaping.repetition_penalty.is_some() {
            self.context.push(token);
        }
        if self.shaping.frequency_penalty != 0.0 || self.shaping.presence_penalty != 0.0 {
            *self.drawn.entry(token).or_default() += 1;
        }
        if let Some(constraint) = &mut self.constraint {
            constraint.advance(token);
        }
        Ok(token)
    }

    /// Shapes `logits` and draws a token from them.
    pub fn sample(&mut self, logits: &Tensor) -> candle_core::Result<u32> {
        let shaped = self.shape(logits)?;
        self.sample_shaped(&shaped)
    }
}

//! Sampling a continuation, with steering artifacts applied or not, and the
//! exact token sequence the model saw while producing it.

use wisent_errors::Fallible as Result;
use candle_core::Tensor;

use crate::{
    cert::{ConceptEntry, clamp_precision},
    failures::{
        refuse,
        runtime::generate::{
            BIAS_TOKEN_PAST, NEW_TOKENS_NONE, PROMPT_TOO_LONG, SAMPLING_SETTING, TEMPERATURE_UNSCALABLE,
            UNSPELLABLE,
        },
    },
    model::{ClampSession, Images, Mode, Network, SteeringLlama, SteeringPlan},
};

use super::super::{Runtime, validate_layers};
use super::sampler::{LogitBias, Sampler, Shaping};

#[derive(Debug, Clone, Copy)]
pub struct GenerationOptions {
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub seed: u64,
    /// Top-k, min-p and the penalties; [`Shaping::NONE`] for none.
    pub shaping: Shaping,
}

/// What one sampling call produced.
///
/// The two token vectors concatenate to the exact sequence the model saw, and
/// `prompt.len()` is the boundary a completion-only loss scores from — which
/// is why the prompt travels back out rather than being re-derived: a caller
/// that tokenized the prompt itself would be trusting two encodes to agree.
#[derive(Debug, Clone)]
pub struct Completion {
    pub prompt: Vec<u32>,
    pub tokens: Vec<u32>,
    pub text: String,
}

impl Runtime {
    /// One unsteered sampled continuation, decoded.
    ///
    /// Everything here is [`Runtime::sample`]; only the text survives, which
    /// is what every caller outside policy optimization wants.
    pub fn generate(&self, prompt: &str, options: GenerationOptions) -> Result<String> {
        Ok(self.sample(prompt, options)?.text)
    }

    /// One unsteered sampled continuation: the prompt as the sampler
    /// tokenized it, the tokens drawn after it, and their text.
    ///
    /// Policy optimization needs all three. It has to score the exact sequence
    /// the policy produced, and decoding to text and re-encoding would not
    /// reliably give that sequence back — a tokenizer is not injective over
    /// its own output. Handing back the ids the sampler actually pushed makes
    /// the scored sequence the sampled sequence by construction.
    pub fn sample(&self, prompt: &str, options: GenerationOptions) -> Result<Completion> {
        // The same mismatch that ruins training ruins decoding: an instruct
        // checkpoint handed a bare prompt continues the text instead of
        // answering it. Under a template the prompt becomes a user turn
        // followed by the marker that opens the assistant's, which is the
        // context the model was post-trained to answer from.
        let tokens = self.encode_prompt(prompt)?;
        self.sample_tokens(tokens, options)
    }

    /// One unsteered sampled continuation of a context that is already
    /// tokenized.
    ///
    /// A conversation of several turns is rendered and tokenized by the
    /// caller, because only the caller knows which turns it holds; the
    /// sampling and the returned split are exactly [`Runtime::sample`]'s.
    pub fn sample_tokens(&self, tokens: Vec<u32>, options: GenerationOptions) -> Result<Completion> {
        self.sample_planned(tokens, None, None, None, options)
    }

    /// [`Runtime::sample_tokens`] with `images` in the cache the decode
    /// reads, set once the cache is built and before the prompt's pass, so
    /// every pass of the continuation sees them.
    pub fn sample_tokens_with_images(
        &self,
        tokens: Vec<u32>,
        images: Images,
        options: GenerationOptions,
    ) -> Result<Completion> {
        self.sample_planned(tokens, None, None, Some(images), options)
    }

    /// The clamp of `concepts` on this model, which
    /// [`Runtime::sample_clamped`] runs on every forward pass. Refused when
    /// the weights are mapped below f32, a vector is of another width or of
    /// zero length, or a concept's layer is one this model lacks.
    pub fn clamp_session(&self, concepts: &[ConceptEntry]) -> Result<ClampSession> {
        clamp_precision(self.precision)?;
        let session = ClampSession::new(concepts, self.hidden_size())?;
        validate_layers(&session.layers(), self.layer_count())?;
        Ok(session)
    }

    /// One sampled answer to `prompt` under `plan` with `clamp` holding
    /// every concept it bounds to its threshold on the state at its layer,
    /// at every position of every forward pass: the whole prompt's on the
    /// first, each sampled token's on every pass after it, so every token
    /// drawn was read off clamped states. What each clamp did is in
    /// `clamp`'s traces after.
    pub fn sample_clamped(
        &self,
        prompt: &str,
        plan: Option<&SteeringPlan>,
        clamp: &mut ClampSession,
        options: GenerationOptions,
    ) -> Result<Completion> {
        let tokens = self.encode_prompt(prompt)?;
        self.sample_planned(tokens, plan, Some(clamp), None, options)
    }

    /// One sampled continuation of `tokens` under a plan the caller built
    /// (`Runtime::steering_plan_composed`), steering only the passes its
    /// scope names, with `clamp` and `images` when given. Every sampling
    /// path of one prompt ends here.
    pub fn sample_planned(
        &self,
        mut tokens: Vec<u32>,
        plan: Option<&SteeringPlan>,
        mut clamp: Option<&mut ClampSession>,
        images: Option<Images>,
        options: GenerationOptions,
    ) -> Result<Completion> {
        let mut sampler = self.sampler(&tokens, options)?;
        let model = match &self.model {
            Network::Causal(model) => model,
            // The prompt is T5's encoder source; the answer is its decoder's.
            Network::EncoderDecoder(model) => {
                return self.sample_encoder_decoder(
                    model,
                    tokens,
                    plan,
                    clamp,
                    options.max_new_tokens,
                    &mut sampler,
                );
            }
        };
        let context_length = self.context_room(model, tokens.len())?;
        let prompt_len = tokens.len();
        let mut cache = self.cache(model, true)?;
        if let Some(images) = images {
            cache.set_images(images);
        }
        // The first step reads the whole prompt; each later one reads only
        // the token the step before it sampled, at its position: the context
        // starts where the tokens before it end.
        let mut context = tokens.clone();
        for _ in 0..options.max_new_tokens {
            let input = Tensor::new(context.as_slice(), &self.device)?.unsqueeze(0)?;
            let index_pos = tokens.len() - context.len();
            // The first pass reads the whole prompt; a plan scoped to one
            // side steers only that side's passes.
            let pass_plan = plan.and_then(|plan| plan.for_pass(index_pos == 0));
            let output = model.forward_clamped(
                &input,
                index_pos,
                &mut cache,
                pass_plan,
                clamp.as_deref_mut(),
            )?;
            // `SteeringLlama::forward_clamped` runs `Mode::DECODE`.
            let logits = output.into_logits(Mode::DECODE.readout)?;
            let next = sampler.sample(&logits.squeeze(0)?)?;
            tokens.push(next);
            context = vec![next];
            if self.eos_tokens.contains(&next) {
                break;
            }
            if tokens.len() >= context_length {
                break;
            }
        }
        let text = self.spell(&tokens[prompt_len..])?;
        let sampled = tokens.split_off(prompt_len);
        Ok(Completion {
            prompt: tokens,
            tokens: sampled,
            text,
        })
    }

    /// `tokens` as text, special tokens left out: how every sampled
    /// continuation's text is spelled, and how a stream spells it so far.
    pub fn spell(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer.decode(tokens, true).map_err(|error| {
            refuse(
                &UNSPELLABLE,
                &[
                    ("tokens", &format!("{tokens:?}")),
                    ("vocabulary", &self.tokenizer.get_vocab_size(true).to_string()),
                    ("error", &error.to_string()),
                ],
            )
        })
    }

    /// The one token `id` as the tokenizer spells it alone, special tokens
    /// kept: how a token's log-probability names it.
    pub fn piece(&self, id: u32) -> Result<String> {
        self.tokenizer.decode(&[id], false).map_err(|error| {
            refuse(
                &UNSPELLABLE,
                &[
                    ("tokens", &format!("[{id}]")),
                    ("vocabulary", &self.tokenizer.get_vocab_size(true).to_string()),
                    ("error", &error.to_string()),
                ],
            )
        })
    }
}

/// Refuses a shaping setting the sampler cannot use: a top-k of zero, a
/// min-p outside `(0, 1]`, a repetition penalty that is not a finite number
/// above zero, or a frequency or presence penalty that is not finite.
/// Checked before a weight is read by every command that takes them.
pub fn check_shaping(shaping: &Shaping) -> Result<()> {
    let refused = |setting: &str, value: String, bound: &str, example: &str| {
        refuse(
            &SAMPLING_SETTING,
            &[("setting", setting), ("value", &value), ("bound", bound), ("example", example)],
        )
    };
    if shaping.top_k == Some(0) {
        return Err(refused("top_k", "0".to_owned(), "a whole number of at least 1", "40"));
    }
    if let Some(min_p) = shaping.min_p.filter(|min_p| !(min_p.is_finite() && *min_p > 0.0 && *min_p <= 1.0)) {
        return Err(refused("min_p", min_p.to_string(), "a number above 0 and at most 1", "0.05"));
    }
    if let Some(penalty) = shaping.repetition_penalty.filter(|penalty| !(penalty.is_finite() && *penalty > 0.0)) {
        return Err(refused("repetition_penalty", penalty.to_string(), "a finite number above 0", "1.1"));
    }
    for (setting, value) in [("frequency_penalty", shaping.frequency_penalty), ("presence_penalty", shaping.presence_penalty)] {
        if !value.is_finite() {
            return Err(refused(setting, value.to_string(), "a finite number", "0.5"));
        }
    }
    Ok(())
}

mod checks;

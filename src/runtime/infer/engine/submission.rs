//! What a request is before it joins the line: one continuation to sample,
//! when two continuations or two prompt passes are one, and the line it is
//! put in.

use std::sync::Arc;

use wisent_errors::Fallible as Result;

use crate::failures::{refuse, runtime::engine::REQUEST_UNFIT};
use crate::lora::Adapters;
use crate::model::{Images, SteeringPlan};

use super::{Engine, GenerationOptions, Request, Ticket, pool};
use crate::runtime::infer::grammar::Grammar;
use crate::runtime::infer::sampler::LogitBias;

/// One continuation to sample: its context, already tokenized, the options
/// it is drawn with, the texts any of which ends it early, the image
/// features its context's image tokens read in its prompt pass, the
/// steering plan every pass of it runs under (each pass its scope names),
/// how many of its most likely tokens' log-probabilities each drawn token
/// reports, the biases added to its logits, the grammar it may only
/// say what it admits of, and the served adapter set its passes run under.
#[derive(Debug, Clone)]
pub struct Submission {
    pub tokens: Vec<u32>,
    pub options: GenerationOptions,
    pub stops: Vec<String>,
    pub images: Option<Images>,
    pub steering: Option<Arc<SteeringPlan>>,
    pub top_logprobs: Option<usize>,
    pub bias: Option<LogitBias>,
    pub grammar: Option<Arc<Grammar>>,
    /// The adapters every pass of it applies in place of the loaded ones
    /// (`ster serve --lora`); `None` runs the model as loaded.
    pub adapter: Option<Arc<Adapters>>,
}

impl Submission {
    /// A continuation of `tokens` drawn with `options`, with no stop text,
    /// no image, no steering, no log-probabilities reported, no bias, no
    /// grammar and the model as loaded.
    pub fn new(tokens: Vec<u32>, options: GenerationOptions) -> Self {
        Self {
            tokens,
            options,
            stops: Vec::new(),
            images: None,
            steering: None,
            top_logprobs: None,
            bias: None,
            grammar: None,
            adapter: None,
        }
    }
}

/// Whether two continuations run under one plan: both under none, or both
/// under the very plan, handed to both.
pub(super) fn same_plan(plan: Option<&Arc<SteeringPlan>>, other: Option<&Arc<SteeringPlan>>) -> bool {
    match (plan, other) {
        (None, None) => true,
        (Some(plan), Some(other)) => Arc::ptr_eq(plan, other),
        _ => false,
    }
}

/// Whether two continuations run under one adapter set: both as loaded, or
/// both under the very set, handed to both.
pub(super) fn same_adapter(adapter: Option<&Arc<Adapters>>, other: Option<&Arc<Adapters>>) -> bool {
    match (adapter, other) {
        (None, None) => true,
        (Some(adapter), Some(other)) => Arc::ptr_eq(adapter, other),
        _ => false,
    }
}

/// What a pass runs under: its steering plan and its served adapter set.
pub(super) type Under<'a> = (Option<&'a Arc<SteeringPlan>>, Option<&'a Arc<Adapters>>);

/// Whether two prompts are one prompt pass: the same tokens, read with the
/// same image features — the very features, handed to both — or with none,
/// under the same plan and adapter set.
pub(super) fn same_prompt(
    tokens: &[u32],
    images: Option<&Images>,
    under: Under<'_>,
    other: &[u32],
    other_images: Option<&Images>,
    other_under: Under<'_>,
) -> bool {
    let images_match = match (images, other_images) {
        (None, None) => true,
        (Some(images), Some(other)) => {
            images.token() == other.token() && images.features().same_storage(other.features())
        }
        _ => false,
    };
    images_match && same_plan(under.0, other_under.0) && same_adapter(under.1, other_under.1) && tokens == other
}

impl Engine<'_> {
    /// Puts `submission` in line, and refuses it now — before any pass —
    /// when a single continuation of it would be refused, or when its
    /// prompt and longest continuation span more blocks than the whole pool
    /// holds.
    pub fn submit(&mut self, submission: Submission) -> Result<Ticket> {
        let Submission { tokens, options, stops, images, steering, top_logprobs, bias, grammar, adapter } = submission;
        if let Some(bias) = &bias {
            self.runtime.check_bias(bias)?;
        }
        let sampler = self.runtime.sampler(&tokens, options)?.with_bias(bias).with_grammar(grammar);
        self.runtime.context_room(self.model, tokens.len())?;
        let prompt = tokens.len();
        let sampled = options.max_new_tokens.min(self.context_length - prompt);
        // The last sampled token is never read back, so its key is never kept.
        let stored = prompt + sampled - 1;
        let (prompt_blocks, own) = pool::need(self.pool.block_tokens(), prompt, stored);
        let need = prompt_blocks + own;
        if need > self.pool.blocks() {
            return Err(refuse(
                &REQUEST_UNFIT,
                &[
                    ("prompt", &prompt.to_string()),
                    ("sampled", &sampled.to_string()),
                    ("need", &need.to_string()),
                    ("block_tokens", &self.pool.block_tokens().to_string()),
                    ("blocks", &self.pool.blocks().to_string()),
                ],
            ));
        }
        let ticket = Ticket(self.tickets);
        self.tickets += 1;
        self.waiting.push_back(Request {
            ticket,
            tokens,
            budget: options.max_new_tokens,
            sampler,
            temperature: options.temperature,
            prompt_blocks,
            own,
            stops,
            images,
            plan: steering,
            adapter,
            top_logprobs,
        });
        Ok(ticket)
    }
}

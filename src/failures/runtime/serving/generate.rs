//! How sampling a continuation fails (src/runtime/infer/generate.rs): the
//! token budget, a prompt the model's context cannot hold, and the sampled
//! tokens the tokenizer cannot spell back.

use wisent_errors::{Cause, Code, Operation};

use super::super::cert::operations::CLAMP;
use super::super::model::weights::LOAD;
use super::super::file::FILE;
use super::super::steering::ARTIFACT;
use super::super::workflow::prompts::PROMPTS;
use super::DOCS;
use super::encode::ENCODE;
use super::steer::STEER;

pub static NEW_TOKENS_NONE: Cause = Cause {
    id: "new-tokens-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "sampling a continuation",
    cause: "max_new_tokens must be greater than zero, or there is nothing to sample",
    observed: "--max-new-tokens {tokens}; the prompt is {prompt} tokens of {model}",
    remedy: "give --max-new-tokens at least 1",
    test: "tests/runtime/generate.sh::no_new_token_is_refused",
};

pub static PROMPT_TOO_LONG: Cause = Cause {
    id: "prompt-too-long",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "sampling a continuation",
    cause: "the prompt is {tokens} tokens, and this model's context holds fewer than {context}",
    observed: "prompt: {tokens} tokens; max_position_embeddings: {context}",
    remedy: "shorten the prompt below {context} tokens, or use a model with a longer context",
    test: "tests/runtime/generate.sh::a_prompt_past_the_context_is_refused",
};

pub static TEMPERATURE_UNSCALABLE: Cause = Cause {
    id: "temperature-unscalable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "sampling a continuation of {model}",
    cause: "the logits are scaled by 1/temperature in f32, and 1/{temperature} is not a number f32 holds (f32's largest is {largest}), so every scaled logit would be infinite or not a number and no token could be drawn",
    observed: "--temperature {temperature}; 1/temperature: {scale}",
    remedy: "give --temperature a number of at least f32's smallest normal number, {least}, or 0 to take the most likely token at every step",
    test: "tests/runtime/generate.sh::a_temperature_past_f32_is_refused",
};

pub static UNSPELLABLE: Cause = Cause {
    id: "unspellable",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "spelling the sampled tokens {tokens}",
    cause: "the tokenizers library cannot turn the sampled ids back into text: an id lies outside the vocabulary its tokenizer.json holds, or its decoder raised on them",
    observed: "token ids: {tokens}; the tokenizer holds {vocabulary} tokens; the library answered: {error}",
    remedy: "use the tokenizer.json the checkpoint was published with, unedited",
    test: "tests/runtime/generate.sh::tokens_the_tokenizer_cannot_spell_are_refused",
};

pub static SAMPLING_SETTING: Cause = Cause {
    id: "sampling-setting",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "sampling a continuation",
    cause: "{setting} {value} is not {bound}, and the sampler takes no other",
    observed: "{setting} {value}",
    remedy: "give {setting} {example}",
    test: "tests/runtime/sampling.sh::a_sampling_setting_out_of_range_is_refused",
};

pub static BIAS_TOKEN_PAST: Cause = Cause {
    id: "bias-token-past",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "biasing the logits of the tokens a request names",
    cause: "logit_bias names token {token}, and this model's tokens are 0 to {last}",
    observed: "logit_bias gives token {token} the bias {bias}; vocabulary of {vocabulary} tokens",
    remedy: "name only token ids from 0 to {last} in logit_bias",
    test: "tests/serve/sampling.sh::a_bias_on_a_token_past_the_vocabulary_is_refused",
};

/// Sampling one continuation, steered or not.
pub static GENERATE: Operation = Operation {
    id: "ster.runtime.generate",
    entries: &[],
    uses: &[&ENCODE, &STEER],
    summary: "sample a continuation of an encoded prompt within the model's context, with steering artifacts added when given, the logits shaped by top-k, min-p, penalties and biases when asked, and spell the sampled tokens",
    docs: DOCS,
    warnings: &[],
    causes: &[&NEW_TOKENS_NONE, &PROMPT_TOO_LONG, &TEMPERATURE_UNSCALABLE, &UNSPELLABLE, &SAMPLING_SETTING, &BIAS_TOKEN_PAST],
};

pub static STRENGTHS_UNPAIRED: Cause = Cause {
    id: "strengths-unpaired",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "pairing each --vector with its --strength",
    cause: concat!("every --vector needs its own --strength, and this run gave {vectors} vector(s) and {strengths} strength(s); ", crate::own_name!(), " assumes no steering scale"),
    observed: "--vector given {vectors} time(s), --strength {strengths} time(s)",
    remedy: "give one --strength after each --vector, in the same order",
    test: "tests/runtime/generate.sh::a_vector_without_its_strength_is_refused",
};

/// Pairing every --vector with its --strength and reading each artifact, as
/// every command that steers takes them.
pub static VECTORS: Operation = Operation {
    id: "ster.runtime.vectors",
    entries: &[],
    uses: &[&ARTIFACT],
    summary: "pair every --vector with the --strength in its place and read each steering artifact, before any weight is mapped",
    docs: DOCS,
    warnings: &[],
    causes: &[&STRENGTHS_UNPAIRED],
};

pub static SYSTEM_EMPTY: Cause = Cause {
    id: "system-empty",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the system turn {path}",
    cause: "the file holds no text, so there is no system turn to give the model",
    observed: "--system {path}: {bytes} bytes of whitespace",
    remedy: "write the system turn into {path}, or leave --system out",
    test: "tests/runtime/generate.sh::an_empty_system_turn_is_refused",
};

/// `ster generate`: a model's continuation of one prompt or of each of a
/// prompt set, steered, adapted or neither.
pub static COMMAND: Operation = Operation {
    id: "ster.generate",
    entries: &[concat!(crate::own_program!(), " generate"), concat!(crate::own_program!(), " request generate")],
    uses: &[&VECTORS, &PROMPTS, &LOAD, &ENCODE, &GENERATE, &CLAMP, &FILE, &super::grammar::GRAMMAR, &crate::failures::tune::reft::REFT],
    summary: "read every steering artifact and the system turn before any weight, load the model with its adapter when one is named, and sample a continuation of each prompt",
    docs: DOCS,
    warnings: &[],
    causes: &[&SYSTEM_EMPTY],
};
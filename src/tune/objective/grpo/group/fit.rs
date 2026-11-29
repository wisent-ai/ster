//! Which prompts a policy-optimization run can train on: the ones whose
//! first turn, images included, leaves room for a whole completion.

use wisent_errors::Fallible as Result;
use candle_core::Tensor;

use super::super::super::super::encode::image_digests;
use crate::{
    failures::{amend, tune::run::nothing_fits},
    runtime::Runtime,
    workflow::{self, PromptSet},
};

/// The indices of `prompts` whose prompt plus its longest possible completion
/// fits in `limit` tokens. Each that does not is skipped with a progress line,
/// and a set none of whose prompts fits is refused. The prompt is measured
/// exactly as the sampler encodes it, through `Runtime::encode_prompt` —
/// inside the chat template's markers when one is applied, after its image
/// tokens when it names images — so a prompt admitted here is one the first
/// turn fits; the sampler tokenizes it again per draw and that encode is the
/// one the scored sequence comes from.
pub(in super::super) fn fitting_prompts(
    runtime: &Runtime,
    prompts: &PromptSet,
    max_new_tokens: usize,
    limit: usize,
) -> Result<Vec<usize>> {
    let mut usable: Vec<usize> = Vec::with_capacity(prompts.prompts.len());
    let mut lengths = Vec::with_capacity(prompts.prompts.len());
    for (index, prompt) in prompts.prompts.iter().enumerate() {
        let measured = || -> Result<Vec<u32>> {
            let ids = runtime.encode_prompt(prompt)?;
            Ok(match prompts.images[index].len() {
                0 => ids,
                count => runtime.place_images(ids, count)?.0,
            })
        };
        let ids = measured().map_err(|error| {
            amend(
                error,
                format!("it was prompt {index} of {}", prompts.prompts.len()),
            )
        })?;
        lengths.push(ids.len() + max_new_tokens);
        if ids.len() + max_new_tokens > limit {
            workflow::progress(format!(
                "skipping prompt {index}: {} prompt tokens plus {max_new_tokens} sampled tokens exceed the {limit} token limit",
                ids.len()
            ));
            continue;
        }
        usable.push(index);
    }
    if usable.is_empty() {
        return Err(nothing_fits("prompt", "train on", lengths, limit));
    }
    Ok(usable)
}

/// Every prompt's preprocessed images, read once before the first step so
/// an image that does not decode is refused before anything is sampled;
/// empty for a text prompt.
pub(in super::super) fn prompt_pixels(runtime: &Runtime, prompts: &PromptSet) -> Result<Vec<Vec<Tensor>>> {
    prompts
        .images
        .iter()
        .enumerate()
        .map(|(index, images)| {
            runtime
                .image_pixels(images)
                .map_err(|error| amend(error, format!("it was prompt {index} of {}", prompts.prompts.len())))
        })
        .collect()
}

/// Adds every prompt's image digests to a run's resume `fingerprint`, so a
/// run resumed over images whose bytes changed is a different run; a text
/// set's fingerprint keeps the keys it always had.
pub(in super::super) fn fingerprint_images(
    fingerprint: &mut std::collections::BTreeMap<String, dane::Value>,
    prompts: &PromptSet,
) -> Result<()> {
    let images = image_digests(prompts.images.iter().map(Vec::as_slice))?;
    if !images.is_empty() {
        fingerprint.insert("image_sha256".to_owned(), dane::Value::from(images));
    }
    Ok(())
}

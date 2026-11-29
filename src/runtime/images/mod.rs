//! Images into a run: each file preprocessed as the checkpoint states, its
//! image tokens placed before the encoded text, and the tower's features
//! handed to the pass that reads them (docs/guide/models/vision.md).

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use candle_core::Tensor;

use crate::failures::{model::vision as causes, refuse};
use crate::model::{Images, Vision};

use super::{Completion, GenerationOptions, Runtime};

impl Runtime {
    /// Each image at `paths`, preprocessed as the checkpoint states:
    /// `[channels, size, size]` F32 on this run's device. No paths read
    /// nothing, on any model.
    pub fn image_pixels(&self, paths: &[PathBuf]) -> Result<Vec<Tensor>> {
        if paths.is_empty() {
            return Ok(Vec::new());
        }
        let vision = tower(self.vision.as_ref(), &self.model_id, paths.len())?;
        paths
            .iter()
            .map(|path| vision.pixels(path, &self.device))
            .collect()
    }

    /// The features of `pixels`, in order, as one pass splices them in,
    /// through every vision adapter the run placed (`--train-vision`), so a
    /// loss over them reaches those adapters.
    pub fn image_features(&self, pixels: &[&Tensor]) -> Result<Images> {
        tower(self.vision.as_ref(), &self.model_id, pixels.len())?.encode(pixels, true)
    }

    /// The same features through the stored tower and projector alone: what
    /// a frozen reference pass (DPO's `Route::Base`) reads.
    pub fn reference_image_features(&self, pixels: &[&Tensor]) -> Result<Images> {
        tower(self.vision.as_ref(), &self.model_id, pixels.len())?.encode(pixels, false)
    }

    /// `ids`, an encoded sequence, with `count` images' runs of image
    /// tokens placed before it, and how many tokens that placed; refused
    /// when the text already encodes to the image token.
    pub fn place_images(&self, ids: Vec<u32>, count: usize) -> Result<(Vec<u32>, usize)> {
        let vision = tower(self.vision.as_ref(), &self.model_id, count)?;
        let per_image = vision.tokens_per_image();
        Ok((
            place(ids, vision.image_token(), per_image, count)?,
            per_image * count,
        ))
    }

    /// `ids` with one image token per feature row of `images` placed before
    /// it: how a context is laid out for features already encoded, turn
    /// after turn of one conversation. Refused when the text already
    /// encodes to the image token.
    pub fn place_image_features(&self, ids: Vec<u32>, images: &Images) -> Result<Vec<u32>> {
        place(ids, images.token(), images.rows()?, 1)
    }

    /// One unsteered sampled continuation of `prompt` read after the
    /// images at `paths`, encoded as [`Runtime::sample`] encodes a prompt.
    pub fn sample_with_images(
        &self,
        prompt: &str,
        paths: &[PathBuf],
        options: GenerationOptions,
    ) -> Result<Completion> {
        let pixels = self.image_pixels(paths)?;
        let (tokens, _) = self.place_images(self.encode_prompt(prompt)?, paths.len())?;
        let held: Vec<&Tensor> = pixels.iter().collect();
        let images = self.image_features(&held)?;
        self.sample_tokens_with_images(tokens, images, options)
    }
}

/// The vision tower of `model`, or the refusal of reading `count` images
/// with a model that has none.
pub(crate) fn tower<'a>(vision: Option<&'a Vision>, model: &str, count: usize) -> Result<&'a Vision> {
    vision.ok_or_else(|| {
        refuse(
            &causes::ABSENT,
            &[("model", model), ("count", &count.to_string())],
        )
    })
}

/// `tokens` after `count` runs of `per_image` copies of `token`: every
/// image's run first, in image order, then the text, BOS included
/// (PaliGemma's `build_string_from_input`). A text that already encodes to
/// `token` is refused, since its positions would take an image's features.
pub(crate) fn place(tokens: Vec<u32>, token: u32, per_image: usize, count: usize) -> Result<Vec<u32>> {
    let spelled: Vec<String> = tokens
        .iter()
        .enumerate()
        .filter(|(_, id)| **id == token)
        .map(|(position, _)| position.to_string())
        .collect();
    let placed = per_image * count;
    if !spelled.is_empty() {
        return Err(refuse(
            &causes::TOKEN_IN_TEXT,
            &[
                ("placed", &placed.to_string()),
                ("token", &token.to_string()),
                ("found", &spelled.len().to_string()),
                ("positions", &spelled.join(", ")),
            ],
        ));
    }
    let mut sequence = vec![token; placed];
    sequence.extend(tokens);
    Ok(sequence)
}

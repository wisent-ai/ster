//! An image file to the pixels the tower reads, as the checkpoint's
//! `preprocessor_config.json` states (Transformers' slow
//! `SiglipImageProcessor`, `models/siglip/image_processing_siglip.py`):
//! decoded to 8-bit RGB, resized to the square side with Pillow's
//! resampler, rescaled, normalised per channel, channels first.

mod resample;

use std::path::Path;

use wisent_errors::Fallible as Result;
use tensory::{Device, Tensor};
use dane::Value;

use crate::failures::{
    file,
    model::{Stated, Unrunnable, settings, stated as shown, vision as causes},
    refuse,
};
use crate::model::keys::{number, stated, text};

use resample::{Filter, resize};

/// The file beside `config.json` that states the preprocessing.
pub(crate) const FILE: &str = "preprocessor_config.json"; // decision-file: the Transformers image processor's file name
/// The processor class the file must name.
const PROCESSOR: &str = "SiglipImageProcessor";
/// What the file and an image are called in a refusal.
const ROLE: &str = "the image preprocessor config";
const IMAGE_ROLE: &str = "an image";
/// The form a refusal of the file's JSON names.
const FORM: &str = "one JSON object of SiglipImageProcessor settings (docs/guide/models/vision.md)";
/// RGB samples per pixel: red, green and blue.
pub(crate) const RGB: usize = 3;

/// The preprocessing one checkpoint states.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Processor {
    pub size: usize,
    pub filter: Filter,
    pub rescale: f64,
    pub mean: [f32; RGB],
    pub std: [f32; RGB],
}

impl Processor {
    /// The preprocessing `path` states for a tower whose square side is
    /// `image_size`.
    pub fn read(path: &Path, image_size: usize) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|error| file::read::refusal_or(&causes::PREPROCESSOR_ABSENT, ROLE, path, &error))?;
        let raw: Value = dane::from_slice(&bytes)
            .map_err(|error| file::json::refusal(ROLE, FORM, path, &error))?;
        let at = path.display();
        if text(&raw, "image_processor_type", path)? != Some(PROCESSOR) {
            return Err(settings(
                Unrunnable::Unimplemented,
                format!("{at} names another image processor; Ster preprocesses as {PROCESSOR} only"),
                shown(&raw, &["image_processor_type"]),
            ));
        }
        for step in ["do_convert_rgb", "do_resize", "do_rescale", "do_normalize"] {
            if stated::<bool>(&raw, step, path)? != Some(true) {
                return Err(settings(
                    Unrunnable::Unimplemented,
                    format!("{at}: {step} is not true; Ster runs every preprocessing step and states none of them off"),
                    shown(&raw, &[step]),
                ));
            }
        }
        let sides = [
            stated::<usize>(&raw, "size.height", path)?,
            stated::<usize>(&raw, "size.width", path)?,
        ];
        if sides != [Some(image_size), Some(image_size)] {
            return Err(settings(
                Unrunnable::Contradictory,
                format!("{at}: size is not {image_size} × {image_size}, the vision_config.image_size of the model's config"),
                shown(&raw, &["size.height", "size.width"]),
            ));
        }
        let filter = stated::<usize>(&raw, "resample", path)?
            .and_then(Filter::from_pillow)
            .or_refuse(&raw, &["resample"], || {
                format!("{at}: resample is absent or names a Pillow filter Ster does not run; state 2 (bilinear) or 3 (bicubic)")
            })?;
        let rescale = number(&raw, "rescale_factor", path)?
            .filter(|factor| factor.is_finite() && *factor > 0.0)
            .or_refuse(&raw, &["rescale_factor"], || {
                format!("{at}: rescale_factor is absent or not a positive finite number")
            })?;
        Ok(Self {
            size: image_size,
            filter,
            rescale,
            mean: triple(&raw, "image_mean", path, |_| true)?,
            std: triple(&raw, "image_std", path, |value| value > 0.0)?,
        })
    }

    /// The image at `path` as the tower reads it: `[3, size, size]` F32.
    pub fn pixels(&self, path: &Path, device: &Device) -> Result<Tensor> {
        let (rgb, width, height) = decode(path)?;
        let values = self.normalise(&rgb, (width, height));
        Ok(Tensor::from_vec(values, (RGB, self.size, self.size), device)?)
    }

    /// Interleaved RGB pixels `width × height` resized, rescaled and
    /// normalised, laid out channels first. Rescaling multiplies in f64 and
    /// keeps an f32, as `image_transforms.rescale` does; normalising is f32
    /// throughout, as `image_transforms.normalize` is.
    pub fn normalise(&self, rgb: &[u8], (width, height): (usize, usize)) -> Vec<f32> {
        let side = self.size;
        let resized = resize(rgb, (width, height), RGB, (side, side), self.filter);
        let plane = side * side;
        let mut values = vec![0.0f32; RGB * plane];
        for (at, pixel) in resized.chunks_exact(RGB).enumerate() {
            for (channel, sample) in pixel.iter().enumerate() {
                let rescaled = (f64::from(*sample) * self.rescale) as f32;
                values[channel * plane + at] = (rescaled - self.mean[channel]) / self.std[channel];
            }
        }
        values
    }
}

/// The three numbers `key` states, R, G and B, each one `admitted`.
fn triple(raw: &Value, key: &str, path: &Path, admitted: impl Fn(f32) -> bool) -> Result<[f32; RGB]> {
    let values: Option<Vec<f32>> = stated::<&[Value]>(raw, key, path)?.and_then(|values| {
        values
            .iter()
            .map(|value| {
                value
                    .as_f64()
                    .map(|value| value as f32)
                    .filter(|value| value.is_finite() && admitted(*value))
            })
            .collect()
    });
    values
        // discarded: values of the wrong count are none
        .and_then(|values| <[f32; RGB]>::try_from(values).ok())
        .or_refuse(raw, &[key], || {
            format!("{}: {key} is not {RGB} finite numbers, one per RGB channel, in range", path.display())
        })
}

/// The file at `path` decoded to interleaved 8-bit RGB, and its size.
/// Alpha is dropped and gray copied to every channel, as Pillow's
/// `convert("RGB")` does; samples wider than 8 bits are refused rather
/// than rounded, since Pillow and this decoder round them differently.
pub(crate) fn decode(path: &Path) -> Result<(Vec<u8>, usize, usize)> {
    let bytes = std::fs::read(path).map_err(|error| file::read::refusal(IMAGE_ROLE, path, &error))?;
    let undecodable = |error: String| {
        refuse(
            &causes::IMAGE_UNDECODABLE,
            &[("path", &path.display().to_string()), ("error", &error)],
        )
    };
    let decoded = multimedia::decode(&bytes).map_err(|error| undecodable(error.to_string()))?;
    if decoded.depth > 8 {
        return Err(undecodable(format!(
            "its samples are {}-bit, and Ster reads 8-bit samples only",
            decoded.depth
        )));
    }
    let rgb = decoded.image.to_rgb();
    let (width, height) = (rgb.width() as usize, rgb.height() as usize);
    Ok((rgb.into_samples(), width, height))
}

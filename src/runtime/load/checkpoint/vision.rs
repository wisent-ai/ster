//! The vision settings a checkpoint states, read beside its decoder config:
//! a Wisent vision-language checkpoint's `vision_config` and the image
//! preprocessing its `preprocessor_config.json` states
//! (docs/guide/models/vision.md). A multimodal config whose decoder sits
//! below a wrapper (Gemma 3's `text_config`) keeps its tower unread.

use wisent_errors::Fallible as Result;
use candle_transformers::models::llama::Config;

use crate::model::vision::{Spec, preprocess};

use super::{Checkpoint, config};

impl Checkpoint {
    /// The tower `config` (this checkpoint's decoder config) carries and
    /// its preprocessing, or `None` for a text-only checkpoint.
    pub(crate) fn vision(&self, decoder: &Config) -> Result<Option<(Spec, preprocess::Processor)>> {
        let (raw, wrapper) = config::read(&self.config, self.layout)?;
        if !wrapper.is_empty() {
            return Ok(None);
        }
        let Some(spec) = Spec::read(&raw, &self.config, decoder.vocab_size, decoder.hidden_size)?
        else {
            return Ok(None);
        };
        let path = match &self.preprocessor {
            Some(path) => path.clone(),
            // fallback: a Hub repository that publishes no preprocessing
            // file; the refusal names where its snapshot would hold it.
            None => self.config.with_file_name(preprocess::FILE),
        };
        let processor = preprocess::Processor::read(&path, spec.image_size)?;
        Ok(Some((spec, processor)))
    }
}

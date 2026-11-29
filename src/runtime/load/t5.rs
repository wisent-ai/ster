//! A T5 checkpoint (`model_type: "t5"`: T5, T5 v1.1, FLAN-T5) loaded as an
//! encoder-decoder network ([`crate::model::t5`]): the prompt read by the
//! encoder, the answer written by the decoder, steering, capture and layer
//! selections addressing the decoder's blocks.
//!
//! What runs on it is what reads a prompt and writes an answer — `ster
//! generate`, extraction and steering of the decoder — and what scores one
//! token sequence from its first position (training, evaluation, parity, the
//! generation engine behind `ster serve`) is refused by name
//! (`ster.model.t5.t5-pass-causal-only`). Adapters are not attached to one:
//! no Ster trainer writes a T5 adapter.

use std::path::Path;

use candle_core::DType;
use candle_nn::VarBuilder;
use dane::Value;
use wisent_errors::Fallible as Result;

use crate::failures::model::{Unrunnable, settings, stated as state_of};
use crate::model::Activation;
use crate::model::Network;
use crate::model::t5::{self, config::{Config, FeedForward}};
use crate::runtime::{DeviceChoice, Runtime, device::Precision};

use super::Checkpoint;

/// `T5Config.feed_forward_proj` when a config leaves it out:
/// https://github.com/huggingface/transformers/blob/v4.23.1/src/transformers/models/t5/configuration_t5.py
const DEFAULT_FEED_FORWARD: &str = "relu";

/// Whether the config `raw` is a T5 checkpoint's.
pub(super) fn is_t5(raw: &Value) -> bool {
    raw.get("model_type").and_then(Value::as_str) == Some("t5")
}

/// The feed-forward `feed_forward_proj` names, read as `T5Config` reads it:
/// `gated-<act>` gates, the activation is the part after the last dash, and
/// `gated-gelu` is the tanh approximation (`gelu_new`).
fn feed_forward(raw: &Value, path: &Path) -> Result<FeedForward> {
    let named = match raw.get("feed_forward_proj") {
        None | Some(Value::Null) => DEFAULT_FEED_FORWARD,
        Some(Value::String(named)) => named.as_str(),
        Some(other) => return Err(crate::model::keys::mistyped("feed_forward_proj", other, "a feed-forward name", path)),
    };
    let parts: Vec<&str> = named.split('-').collect();
    let gated = parts.len() == 2 && parts[0] == "gated";
    let activation = match (named, parts.last().copied()) {
        ("gated-gelu", _) => Activation::GeluTanh,
        (_, Some("relu")) if parts.len() <= 2 => Activation::Relu,
        (_, Some("gelu")) if parts.len() <= 2 => Activation::Gelu,
        (_, Some("gelu_new")) if parts.len() <= 2 => Activation::GeluTanh,
        (_, Some("silu")) if parts.len() <= 2 => Activation::Silu,
        _ => {
            return Err(settings(
                Unrunnable::Unimplemented,
                format!(
                    "{} names feed_forward_proj {named:?}; {} runs relu, gelu, gelu_new and silu, each gated (gated-<act>) or not",
                    path.display(),
                    crate::own_name!()
                ),
                state_of(raw, &["feed_forward_proj"]),
            ));
        }
    };
    if parts.len() == 2 && !gated {
        return Err(settings(
            Unrunnable::Malformed,
            format!("{} names feed_forward_proj {named:?}; a two-part name is gated-<act>", path.display()),
            state_of(raw, &["feed_forward_proj"]),
        ));
    }
    Ok(FeedForward { gated, activation })
}

/// The T5 checkpoint `source` (its config `raw`), as `model`, mapped at
/// `precision` on `device`.
pub(super) fn load(source: Checkpoint, raw: &Value, model: &str, device: DeviceChoice, precision: Precision) -> Result<Runtime> {
    let device = device.resolve()?;
    let dtype = precision.dtype(&device, model)?;
    let config = Config::read(raw, feed_forward(raw, &source.config)?, &source.config)?;
    let tokenizer = crate::runtime::vocabulary::load(&source.tokenizer, source.tokenizer_config.as_deref())?;
    // SAFETY: as for every safetensors checkpoint (`BaseLoad::builder`): the
    // files are mapped read-only and sound while nothing rewrites them.
    let builder = unsafe { VarBuilder::from_mmaped_safetensors(&source.weights, dtype, &device) }
        .map_err(|error| crate::failures::model::weights_unfit(model, error))?;
    let eos_tokens = config.eos.iter().copied().collect();
    let network = t5::Model::load(builder, config, crate::lora::Adapters::default(), model)?;
    Ok(Runtime {
        model_id: model.to_owned(),
        revision: source.revision.clone(),
        tokenizer,
        model: Network::EncoderDecoder(network),
        device,
        dtype,
        precision,
        param_dtype: DType::F32,
        eos_tokens,
        weights: source.weights.clone(),
        chat: source.chat(),
        vision: None,
        chat_status: crate::chat::Status::Off,
        trains_base: false,
        tokens: std::sync::OnceLock::new(),
    })
}

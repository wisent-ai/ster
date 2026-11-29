//! What the three loaders share: the checkpoint resolved, its config parsed and
//! its weights mapped.

use std::{collections::BTreeSet, path::PathBuf};

use wisent_errors::Fallible as Result;
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use candle_transformers::models::llama::Config;
use tokenizers::Tokenizer;

use crate::{
    chat,
    failures::{file, model::weights as causes, refuse, refuse_from},
    lora,
    model::{Architecture, Network, SteeringLlama, StoredNames, Vision, vision},
    runtime::{DeviceChoice, Runtime, device::Precision},
};

use super::{Checkpoint, Layout, gguf, hy_v4, quantized::{Dequantizing, Quantization}};

/// Everything the three loaders share, held between resolving the checkpoint
/// and mapping its weights.
///
/// The split exists because `load_trainable` has to size its adapters from the
/// config *before* the base weights are mapped, and because three copies of
/// the config parsing, the architecture refusal, and the tokenizer load would
/// drift the moment one of them gained a check the other two did not.
pub(super) struct BaseLoad {
    pub(super) tokenizer: Tokenizer,
    pub(super) config: Config,
    pub(super) architecture: Architecture,
    pub(super) weights: Vec<PathBuf>,
    pub(super) layout: Layout,
    pub(super) revision: Option<String>,
    pub(super) eos_tokens: BTreeSet<u32>,
    pub(super) chat: std::result::Result<Option<chat::Template>, wisent_errors::Fault>,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) precision: Precision,
    pub(super) param_dtype: DType,
    /// The vision tower's settings and preprocessing, when the config
    /// states `vision_config` (docs/guide/models/vision.md).
    pub(super) vision: Option<(vision::Spec, vision::preprocess::Processor)>,
    /// How the weights are quantized, when the config states it; they are
    /// dequantized as they are mapped.
    pub(super) quantization: Option<Quantization>,
}

impl BaseLoad {
    pub(super) fn resolve(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        precision: Precision,
    ) -> Result<Self> {
        Self::from_source(Checkpoint::resolve(model, revision)?, model, device, precision)
    }

    /// The same, for a checkpoint already resolved.
    pub(super) fn from_source(
        source: Checkpoint,
        model: &str,
        device: DeviceChoice,
        precision: Precision,
    ) -> Result<Self> {
        let device = device.resolve()?;
        let dtype = precision.dtype(&device, model)?;
        // Never the base dtype. Everything this run creates and steps stays in
        // single precision whatever the frozen weights are mapped at.
        let param_dtype = DType::F32;
        let (config, architecture, eos_tokens) = source.decoder_config()?;
        let vision = source.vision(&config)?;
        let (raw, _) = super::config::read(&source.config, source.layout)?;
        let quantization = Quantization::read(&raw, &source.config)?;
        // A template that does not compile is kept as its refusal, raised
        // only by a run that asks for the template.
        let chat = source.chat();
        let tokenizer = crate::runtime::vocabulary::load(
            &source.tokenizer,
            source.tokenizer_config.as_deref(),
        )?;
        Ok(Self {
            tokenizer,
            config,
            architecture,
            weights: source.weights,
            layout: source.layout,
            revision: source.revision,
            eos_tokens,
            chat,
            device,
            dtype,
            precision,
            param_dtype,
            vision,
            quantization,
        })
    }

    /// Maps the base weights read-only. Nothing here is registered in a
    /// `VarMap`, so the base stays frozen whichever loader called it. A
    /// Mistral-format checkpoint answers each Transformers name from its own,
    /// and so do an HY-V4 checkpoint under its release names and a
    /// DeepSeek-V4 checkpoint in DeepSeek's own layout (`embed`,
    /// `layers.{i}.attn.wq_a`, `ffn.experts`).
    pub(super) fn builder(&self) -> Result<VarBuilder<'static>> {
        let layout = self.layout;
        let builder = match layout {
            // One GGUF file: each tensor is dequantized at this run's dtype
            // under the Transformers name the decoder asks for.
            Layout::Gguf => {
                let [file] = self.weights.as_slice() else {
                    return Err(refuse(
                        &causes::GGUF_SEVERAL,
                        &[
                            ("count", &self.weights.len().to_string()),
                            ("files", &self.shown_weights()),
                        ],
                    ));
                };
                VarBuilder::from_backend(
                    Box::new(gguf::GgufWeights::open(file)?),
                    self.dtype,
                    self.device.clone(),
                )
            }
            Layout::Transformers if self.quantization.is_some() => {
                let quantization = self.quantization.expect("the arm is taken only with a quantization");
                // SAFETY: as for unquantized safetensors below: mapped
                // read-only, and sound while nothing truncates or rewrites
                // the files.
                let dequantizing = unsafe { Dequantizing::open(&self.weights, quantization) }
                    .map_err(|error| self.unmappable(error))?;
                VarBuilder::from_backend(Box::new(dequantizing), self.dtype, self.device.clone())
            }
            Layout::Transformers | Layout::Mistral => {
                // SAFETY: the safetensors files are mapped read-only and their
                // bytes are read as tensors for as long as the builder lives.
                // That is sound only while no process truncates or rewrites
                // them: a Hub download is a content-addressed blob in the
                // cache that nothing writes once it is complete, and a local
                // directory is the user's to leave alone while Ster runs.
                // This process only reads them. A file cut short under the
                // mapping ends the process with SIGBUS; one rewritten in place
                // gives the model whatever bytes are there now.
                let mapped = unsafe {
                    VarBuilder::from_mmaped_safetensors(&self.weights, self.dtype, &self.device)
                }
                .map_err(|error| self.unmappable(error))?;
                match (layout, self.architecture.stored_names) {
                    (Layout::Mistral, _) => {
                        mapped.rename_f(move |name: &str| layout.stored_name(name))
                    }
                    (_, StoredNames::HyV4) => {
                        let names = hy_v4::StoredNames::read(&self.weights)
                            .map_err(|error| self.unmappable(error))?;
                        mapped.rename_f(move |name: &str| names.stored(name))
                    }
                    (_, StoredNames::Transformers) => mapped,
                }
            }
        };
        if self.architecture.compressed.is_none() {
            return Ok(builder);
        }
        let root = ["", "model."]
            .into_iter()
            .find(|root| builder.contains_tensor(&format!("{root}embed.weight")));
        Ok(match root {
            Some(root) => {
                let key_value_norm =
                    if builder.contains_tensor(&format!("{root}layers.0.attn.kv_norm.weight")) {
                        "kv_norm"
                    } else {
                        "norm"
                    };
                let names = crate::model::NativeNames {
                    root: root.to_owned(),
                    key_value_norm,
                };
                builder.rename_f(move |name: &str| names.stored(name))
            }
            None => builder,
        })
    }

    /// The weights as a refusal lists them.
    fn shown_weights(&self) -> String {
        self.weights
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The refusal of safetensors weights that cannot be mapped: the file
    /// Candle names unreadable or not safetensors (the `ster.file` layer's
    /// cause), or the mapping the system refused.
    pub(super) fn unmappable(&self, error: candle_core::Error) -> wisent_errors::Fault {
        if let Some(path) = mapped_path(&error) {
            return match file::tensors::io(&error) {
                Some(io) => file::read::refusal("a weight file", path, io),
                None => file::tensors::read_refusal("a weight file", path, &error),
            };
        }
        let said = error.to_string();
        refuse_from(
            &causes::SAFETENSORS_UNMAPPABLE,
            &[
                ("count", &self.weights.len().to_string()),
                ("files", &self.shown_weights()),
                ("error", &said),
            ],
            error.into(),
        )
    }

    /// The decoder built from the mapped weights with `adapters` attached;
    /// a tensor the config sizes otherwise than the checkpoint stores it is
    /// refused naming both shapes. At a quantized precision every projection
    /// weight is quantized as it is read (`crate::model::quantized_weights`),
    /// and how many were, and kept, is said.
    pub(super) fn decoder(&self, model: &str, adapters: lora::Adapters) -> Result<SteeringLlama> {
        let builder = self.builder()?;
        let (builder, quantized) = match self.precision.quantized() {
            Some(format) => {
                let (builder, counted) = crate::model::quantized_weights::builder(builder, format, &self.architecture);
                (builder, Some(counted))
            }
            None => (builder, None),
        };
        let decoder = SteeringLlama::load_with_adapters(
            builder,
            self.config.clone(),
            self.architecture.clone(),
            adapters,
        )
        .map_err(|error| crate::failures::model::weights_unfit(model, error))?;
        if let Some(counted) = quantized {
            let (held, kept) = counted.counts();
            crate::workflow::progress(format!(
                "{model}: {held} projection weights held at {}, {kept} kept at f32 for a row that is not whole blocks",
                self.precision.name()
            ));
        }
        Ok(decoder)
    }

    /// The run over `model`, with the vision tower and projector mapped
    /// from the same weights when the checkpoint states them, and every
    /// vision adapter `model`'s adapters hold placed beside them.
    pub(super) fn finish(self, model_id: &str, model: SteeringLlama) -> Result<Runtime> {
        let vision = match &self.vision {
            Some((spec, processor)) => Some(
                Vision::load(spec.clone(), processor.clone(), &self.builder()?, model.adapters())
                    .map_err(|error| crate::failures::model::weights_unfit(model_id, error))?,
            ),
            None => None,
        };
        Ok(Runtime {
            model_id: model_id.to_owned(),
            revision: self.revision,
            tokenizer: self.tokenizer,
            model: Network::Causal(model),
            device: self.device,
            dtype: self.dtype,
            precision: self.precision,
            param_dtype: self.param_dtype,
            eos_tokens: self.eos_tokens,
            weights: self.weights,
            chat: self.chat,
            vision,
            chat_status: chat::Status::Off,
            trains_base: false,
            tokens: std::sync::OnceLock::new(),
        })
    }
}

/// The weight file a Candle mapping error names, under any backtrace or
/// context it carries.
fn mapped_path(error: &candle_core::Error) -> Option<&std::path::Path> {
    match error {
        candle_core::Error::WithPath { path, .. } => Some(path),
        candle_core::Error::WithBacktrace { inner, .. }
        | candle_core::Error::Context { inner, .. } => mapped_path(inner),
        _ => None,
    }
}

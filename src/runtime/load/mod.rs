//! Bringing a checkpoint into memory: the loaders an operator reaches, what
//! the three of them share, and the artifacts that may be attached on the way.

use std::path::Path;

use wisent_errors::Fallible as Result;
use candle_nn::VarMap;

use crate::{
    failures::{model::weights as causes, refuse},
    lora,
};

use super::{DeviceChoice, Runtime, device::Precision, validate_layers};

/// What a refusal of a T5 checkpoint names as the pass served adapters run in.
const SERVED_PASS: &str = concat!(crate::own_program!(), " serve --lora");

/// Refuses a setting a config states that the decoder cannot run, through
/// the declared cause of its reason (`ster.model.config.settings-*`, one per
/// [`Unrunnable`](crate::failures::model::Unrunnable) kind): `Unimplemented`,
/// `Contradictory`, `OutOfRange`, `Incomplete` or `Malformed`, the first
/// argument. The refusal's observed state is what the config states for the
/// keys the sentence names: `refused!(Kind, in raw, ["key", ...],
/// sentence...)` reads them from the config object `raw` (a dotted key
/// through nested objects), and `refused!(Kind, ["key" => value, ...],
/// sentence...)` names values the reading already holds, such as a
/// `rope_scaling` taken out of the config. The rest is the sentence, as
/// `format!` takes it. Every family's reading, and the Mistral and HY-V4
/// conversions, refuse through it.
macro_rules! refused {
    ($kind:ident, in $config:expr, [$($key:expr),* $(,)?], $($sentence:tt)*) => {
        return Err($crate::failures::model::settings(
            $crate::failures::model::Unrunnable::$kind,
            format!($($sentence)*),
            $crate::failures::model::stated(
                $config,
                &[$(::std::convert::AsRef::<str>::as_ref(&$key)),*],
            ),
        ))
    };
    ($kind:ident, [$($key:expr => $value:expr),* $(,)?], $($sentence:tt)*) => {
        return Err($crate::failures::model::settings(
            $crate::failures::model::Unrunnable::$kind,
            format!($($sentence)*),
            [$(format!("{}: {}", $key, $value)),*].join(", "),
        ))
    };
}

mod base;
mod checkpoint;
mod config;
mod full;
mod family;
mod gguf;
mod hy_v4;
mod mistral;
mod quantized;
mod t5;
mod trainable;

use base::BaseLoad;
pub use checkpoint::Checkpoint;
pub use mistral::Layout;

impl Runtime {
    /// Loads the frozen base model with no adapters attached, in F32.
    pub fn load(model: &str, revision: Option<&str>, device: DeviceChoice) -> Result<Self> {
        Self::load_at(model, revision, device, Precision::F32)
    }

    /// The same load at a stated precision.
    ///
    /// A separate entry point rather than a fifth argument on `load`, because
    /// the dtype is fixed while the weights are mapped and cannot be a setter
    /// the way the chat template is — and because every caller that has no
    /// opinion should keep mapping F32 without being asked to say so. The four
    /// loaders below pair the same way.
    pub fn load_at(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        precision: Precision,
    ) -> Result<Self> {
        // A T5 checkpoint is an encoder-decoder network of its own; every
        // other is read as a causal decoder.
        let source = Checkpoint::resolve(model, revision)?;
        let (raw, _) = config::read(&source.config, source.layout)?;
        if t5::is_t5(&raw) {
            return t5::load(source, &raw, model, device, precision);
        }
        let base = BaseLoad::from_source(source, model, device, precision)?;
        let model_impl = base.decoder(model, lora::Adapters::default())?;
        base.finish(model, model_impl)
    }

    /// Loads a model with frozen LoRA adapters read from an artifact.
    ///
    /// The identity checks mirror the ones `generate` runs against a steering
    /// artifact: an adapter trained against a different checkpoint or a
    /// different width is not merely inaccurate, it is a shape error waiting
    /// to surface halfway through a decode, so it is refused at load time.
    pub fn load_with_adapter(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        adapter: &Path,
    ) -> Result<Self> {
        Self::load_with_adapter_at(model, revision, device, adapter, Precision::F32)
    }

    /// The same load at a stated precision. A frozen adapter is cast to the
    /// base dtype on the way in, so an artifact trained in F32 attaches to a
    /// half-precision model and the whole graph stays one dtype — there is
    /// nothing to keep in F32 here, because nothing is being stepped.
    pub fn load_with_adapter_at(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        adapter: &Path,
        precision: Precision,
    ) -> Result<Self> {
        Ok(Self::load_artifact_at(
            model,
            revision,
            device,
            adapter,
            lora::Kind::Adapter,
            precision,
        )?
        .0)
    }

    /// The same load, for an artifact that must be of a stated `kind`, giving
    /// the caller the artifact back as well.
    ///
    /// A reward model's scalar head lives in the same file as its adapters, so
    /// the caller that wants the head needs the document the adapters came out
    /// of — handing it back beats reading the file twice. The kind is required
    /// rather than reported: an artifact that says what it is only helps if
    /// applying it somewhere it does not belong is a refusal.
    pub fn load_artifact(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        path: &Path,
        kind: lora::Kind,
    ) -> Result<(Self, lora::Artifact)> {
        Self::load_artifact_at(model, revision, device, path, kind, Precision::F32)
    }

    /// The same load at a stated precision.
    pub fn load_artifact_at(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        path: &Path,
        kind: lora::Kind,
        precision: Precision,
    ) -> Result<(Self, lora::Artifact)> {
        let base = BaseLoad::resolve(model, revision, device, precision)?;
        let artifact = lora::Artifact::load(path, &base.device)?;
        // A reward model's adapters exist to make its head separate, not to
        // change what the model writes; a generation adapter has no head to
        // score with. Either substitution answers a question nobody asked, and
        // does it plausibly, which is the reason it is refused rather than
        // reported.
        let shown = path.display().to_string();
        let refuse_kind = |found: &str, wanted: &str| {
            refuse(
                &causes::ARTIFACT_KIND,
                &[
                    ("path", &shown),
                    ("model", model),
                    ("found", found),
                    ("wanted", wanted),
                    ("kind", artifact.kind.name()),
                ],
            )
        };
        match (kind, artifact.kind) {
            (lora::Kind::Adapter, lora::Kind::Reward) => {
                return Err(refuse_kind("reward model", "generation adapter"));
            }
            (lora::Kind::Reward, lora::Kind::Adapter) => {
                return Err(refuse_kind("generation adapter", "reward model"));
            }
            _ => {}
        }
        if artifact.model != model {
            return Err(refuse(
                &causes::ARTIFACT_MODEL,
                &[
                    ("path", &shown),
                    ("model", &format!("{model:?}")),
                    ("trained", &format!("{:?}", artifact.model)),
                ],
            ));
        }
        if artifact.hidden_size != base.config.hidden_size {
            return Err(refuse(
                &causes::ARTIFACT_WIDTH,
                &[
                    ("path", &shown),
                    ("model", model),
                    ("trained", &artifact.hidden_size.to_string()),
                    ("width", &base.config.hidden_size.to_string()),
                ],
            ));
        }
        validate_layers(&artifact.layers, base.config.num_hidden_layers)?;
        base.architecture
            .check_targets(&artifact.targets, &base.config, model)?;
        artifact.validate_widths(lora::Widths::for_decoder(&base.config, &base.architecture))?;
        artifact.vision_fit(base.vision.as_ref().map(|(vision, _)| vision), model)?;
        let adapters = lora::Adapters::from_artifact(&artifact, &base.device, base.dtype)?;
        let model_impl = base.decoder(model, adapters)?;
        Ok((base.finish(model, model_impl)?, artifact))
    }

    /// The generation adapter at `path` as a set a pass may be sampled
    /// under in place of the loaded adapters ([`lora::served`]), through
    /// every check attaching it at load makes: a generation adapter, of
    /// this model, as wide, at layers and targets it has, its factors fitting
    /// each projection. An adapter on the vision tower is refused: the image
    /// path keeps the adapters it was loaded with.
    pub fn served_adapters(&self, path: &Path) -> Result<std::sync::Arc<lora::Adapters>> {
        let model = self.model.causal(SERVED_PASS)?;
        let config = model.config();
        let architecture = model.architecture();
        let artifact = lora::Artifact::load(path, &self.device)?;
        let shown = path.display().to_string();
        if artifact.kind == lora::Kind::Reward {
            return Err(refuse(
                &causes::ARTIFACT_KIND,
                &[
                    ("path", &shown),
                    ("model", &self.model_id),
                    ("found", "reward model"),
                    ("wanted", "generation adapter"),
                    ("kind", artifact.kind.name()),
                ],
            ));
        }
        if artifact.model != self.model_id {
            return Err(refuse(
                &causes::ARTIFACT_MODEL,
                &[
                    ("path", &shown),
                    ("model", &format!("{:?}", self.model_id)),
                    ("trained", &format!("{:?}", artifact.model)),
                ],
            ));
        }
        if artifact.hidden_size != config.hidden_size {
            return Err(refuse(
                &causes::ARTIFACT_WIDTH,
                &[
                    ("path", &shown),
                    ("model", &self.model_id),
                    ("trained", &artifact.hidden_size.to_string()),
                    ("width", &config.hidden_size.to_string()),
                ],
            ));
        }
        validate_layers(&artifact.layers, config.num_hidden_layers)?;
        architecture.check_targets(&artifact.targets, config, &self.model_id)?;
        artifact.validate_widths(lora::Widths::for_decoder(config, architecture))?;
        let adapters = lora::Adapters::from_artifact(&artifact, &self.device, self.dtype)?;
        if let Some(module) = adapters.vision_modules().first() {
            return Err(refuse(
                &crate::failures::runtime::serve::LORA_VISION,
                &[("path", &shown), ("module", module)],
            ));
        }
        Ok(std::sync::Arc::new(adapters))
    }
}

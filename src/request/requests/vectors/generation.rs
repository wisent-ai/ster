//! A generate request: the prompt, the steering it is answered under, the
//! sampling, and what the answer is held to or monitored along.

use super::*;

#[derive(Debug, FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::request) struct GenerateRequest {
    #[data(flatten)]
    pub(in crate::request) model: ModelRequest,
    #[data(default)]
    pub(in crate::request) prompt: String,
    /// Steering artifacts added during generation, each at its own
    /// strength; empty generates unsteered. Token budget, temperature and
    /// seed are the caller's; Ster assumes none. Temperature zero is argmax.
    #[data(default)]
    pub(in crate::request) steering: Vec<SteeringPart>,
    /// Steering artifacts whose directions are written out of the residual
    /// stream at the layers they carry, as `--ablate` names them.
    #[data(default)]
    pub(in crate::request) ablate: Vec<String>,
    /// One-layer steering artifacts whose direction is written out at every
    /// layer, as `--ablate-everywhere` names them.
    #[data(default)]
    pub(in crate::request) ablate_everywhere: Vec<String>,
    /// `all`, `prompt` or `generated`, as `--steer-positions` takes it;
    /// absent is `all`.
    #[data(default)]
    pub(in crate::request) steer_positions: Option<String>,
    /// The condition steering applies under, as `--condition`,
    /// `--condition-layer`, `--condition-threshold` and `--condition-below`
    /// name it.
    #[data(default)]
    pub(in crate::request) condition: Option<ConditionPart>,
    /// A frozen LoRA adapter artifact trained for this exact model. Ster
    /// refuses a mismatch rather than steering the wrong residual stream.
    #[data(default)]
    pub(in crate::request) adapter: Option<String>,
    pub(in crate::request) max_new_tokens: usize,
    pub(in crate::request) temperature: f64,
    /// Nucleus mass; absent samples from the whole distribution.
    #[data(default)]
    pub(in crate::request) top_p: Option<f64>,
    pub(in crate::request) seed: u64,
    /// `topK`, `minP`, `repetitionPenalty`, `frequencyPenalty` and
    /// `presencePenalty`, as the flags of the same names take them; each
    /// absent shapes nothing.
    #[data(default)]
    pub(in crate::request) top_k: Option<usize>,
    #[data(default)]
    pub(in crate::request) min_p: Option<f64>,
    #[data(default)]
    pub(in crate::request) repetition_penalty: Option<f32>,
    #[data(default)]
    pub(in crate::request) frequency_penalty: Option<f32>,
    #[data(default)]
    pub(in crate::request) presence_penalty: Option<f32>,
    /// Texts any of which ends the answer, cut from it, as `--stop` names them.
    #[data(default)]
    pub(in crate::request) stop: Vec<String>,
    /// The artifact and layer every answer token is read along, as
    /// `--monitor` and `--monitor-layer` name them.
    #[data(default)]
    pub(in crate::request) monitor: Option<MonitorPart>,
    /// A JSON schema file the answer is held to, as `--json-schema` names it.
    #[data(default)]
    pub(in crate::request) json_schema: Option<String>,
    /// A pattern the answer is held to, as `--regex` gives it.
    #[data(default)]
    pub(in crate::request) regex: Option<String>,
    /// `auto` renders the prompt through the model's own chat template when
    /// it publishes one, `off` sends raw text. An instruct checkpoint handed
    /// a bare prompt continues it instead of answering it.
    #[data(default = "default_chat_template")]
    pub(in crate::request) chat_template: ChatChoice,
    #[data(default = "default_precision")]
    pub(in crate::request) precision: Precision,
}

/// One steering artifact and the scale it is added at: `strength`, one
/// number for every layer it carries, or `layerStrengths`, a number per
/// layer keyed by the layer. Exactly one is given: Ster assumes no steering
/// scale.
#[derive(Debug, FromData)]
#[data(rename_all = "camelCase", deny_unknown_fields)]
pub(in crate::request) struct SteeringPart {
    pub(in crate::request) vector: String,
    #[data(default)]
    pub(in crate::request) strength: Option<f64>,
    #[data(default)]
    pub(in crate::request) layer_strengths: Option<std::collections::BTreeMap<String, f64>>,
}

impl SteeringPart {
    /// The strength this part names, read as `--strength` reads its
    /// spelling; refused when it names none or both.
    pub(in crate::request) fn strength(&self) -> Result<ster::runtime::StrengthSpec> {
        use ster::failures::{refuse, runtime::steer::STRENGTH_UNREADABLE};
        match (self.strength, &self.layer_strengths) {
            (Some(strength), None) => Ok(ster::runtime::StrengthSpec::Uniform(strength)),
            (None, Some(layers)) if !layers.is_empty() => {
                let spelled: Vec<String> =
                    layers.iter().map(|(layer, value)| format!("{layer}:{value}")).collect();
                ster::runtime::StrengthSpec::parse(&spelled.join(","))
            }
            _ => Err(refuse(
                &STRENGTH_UNREADABLE,
                &[
                    ("given", &format!("steering part {:?}", self.vector)),
                    ("part", "give exactly one of strength and a non-empty layerStrengths"),
                ],
            )),
        }
    }
}

/// What a generate request's answer tokens are monitored along.
#[derive(Debug, FromData)]
#[data(rename_all = "camelCase", deny_unknown_fields)]
pub(in crate::request) struct MonitorPart {
    pub(in crate::request) vector: String,
    pub(in crate::request) layer: usize,
}

/// The condition of a generate request: the artifact, the layer it is read
/// at, the threshold, and whether steering applies at or below it.
#[derive(Debug, FromData)]
#[data(rename_all = "camelCase", deny_unknown_fields)]
pub(in crate::request) struct ConditionPart {
    pub(in crate::request) vector: String,
    pub(in crate::request) layer: usize,
    pub(in crate::request) threshold: f64,
    #[data(default)]
    pub(in crate::request) below: bool,
}

impl Validate for GenerateRequest {
    fn validate(&self) -> Result<()> {
        self.model.check("generate")?;
        for (index, part) in self.steering.iter().enumerate() {
            require(
                &part.vector,
                "generate",
                &format!("steering[{index}].vector"),
                ARTIFACT,
                "--vector",
            )?;
        }
        require(&self.prompt, "generate", "prompt", "the text the model continues", "--prompt")
    }
}


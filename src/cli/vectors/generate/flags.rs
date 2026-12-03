//! The flags `ster generate` shares with the commands that steer a model the
//! same way: the steering artifacts and their strengths, the logit shaping,
//! and the condition read on each prompt.

use super::*;

/// The steering flags `ster generate`, `ster decide`, `ster decisions
/// benchmark`, `ster serve` and `ster tune distill` share: any number of
/// steering artifacts, each at its own strength (one number, or one per
/// layer), summed into one plan, and any number of directions written out
/// of the residual stream. A `tune/distill` request body holds them under
/// the same names, camelCased, each a list as the repeated flag is.
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(in crate::cli) struct SteeringArgs {
    /// Steering artifact to add to the residual stream; repeat it to steer
    /// several traits at once, each with the --strength in the same place.
    #[arg(long)]
    #[data(default)]
    pub(in crate::cli) vector: Vec<PathBuf>,
    #[arg(long, requires = "vector", allow_hyphen_values = true, help = concat!("Scale on the --vector in the same place: one number for every layer it carries, or layer:strength pairs separated by commas (8:4,9:2) that scale each named layer on its own and leave the layers not named unsteered; one per --vector, which it belongs to, and ", ster::own_name!(), " assumes none"))]
    #[data(default)]
    strength: Vec<String>,
    /// Steering artifact whose direction at each layer it carries is
    /// written out of the residual stream at that layer: the state's
    /// projection on it is subtracted before any vector is added there.
    /// Repeat it to write out several.
    #[arg(long)]
    #[data(default)]
    pub(in crate::cli) ablate: Vec<PathBuf>,
    /// Steering artifact of one layer whose direction is written out of the
    /// residual stream at every layer of the model. Repeat it for several.
    #[arg(long)]
    #[data(default)]
    pub(in crate::cli) ablate_everywhere: Vec<PathBuf>,
}

/// Every steering document a run names, read before a weight is mapped,
/// with each --vector's strength read.
#[derive(Debug)]
pub(in crate::cli) struct SteeringInputs {
    pub(in crate::cli) vectors: Vec<(PathBuf, SteeringArtifact)>,
    pub(in crate::cli) strengths: Vec<StrengthSpec>,
    pub(in crate::cli) ablated: Vec<(PathBuf, SteeringArtifact, Reach)>,
}

impl SteeringArgs {
    /// Every artifact named, once each --vector is checked to have its
    /// --strength and every strength reads. A caller reads them before a
    /// single weight is mapped, so the wrong file is refused before the
    /// checkpoint is paid for.
    pub(in crate::cli) fn read(&self) -> Result<SteeringInputs> {
        if self.vector.len() != self.strength.len() {
            return Err(refuse(
                &STRENGTHS_UNPAIRED,
                &[
                    ("vectors", &self.vector.len().to_string()),
                    ("strengths", &self.strength.len().to_string()),
                ],
            ));
        }
        let strengths = self
            .strength
            .iter()
            .map(|given| StrengthSpec::parse(given))
            .collect::<Result<Vec<_>>>()?;
        let vectors = self
            .vector
            .iter()
            .map(|path| Ok((path.clone(), SteeringArtifact::load(path)?)))
            .collect::<Result<Vec<_>>>()?;
        let ablated = self
            .ablate
            .iter()
            .map(|path| (path, Reach::Layers))
            .chain(self.ablate_everywhere.iter().map(|path| (path, Reach::Everywhere)))
            .map(|(path, reach)| Ok((path.clone(), SteeringArtifact::load(path)?, reach)))
            .collect::<Result<Vec<_>>>()?;
        Ok(SteeringInputs {
            vectors,
            strengths,
            ablated,
        })
    }

    /// Says, for each artifact, where its provenance differs from the loaded
    /// `runtime`'s.
    pub(in crate::cli) fn warn_on_provenance(&self, runtime: &Runtime) {
        for path in self.vector.iter().chain(&self.ablate).chain(&self.ablate_everywhere) {
            tune::warn_on_provenance(path, "direction", runtime);
        }
    }
}

impl SteeringInputs {
    /// What these documents ask of the residual stream, on the passes
    /// `scope` names.
    pub(in crate::cli) fn steering(&self, scope: Scope) -> Steering<'_> {
        Steering {
            parts: self
                .vectors
                .iter()
                .zip(&self.strengths)
                .map(|((_, artifact), strength)| (artifact, strength.clone()))
                .collect(),
            ablations: self
                .ablated
                .iter()
                .map(|(_, artifact, reach)| (artifact, *reach))
                .collect(),
            scope,
        }
    }

    /// The path each added artifact was named by, in order.
    pub(in crate::cli) fn paths(&self) -> Vec<PathBuf> {
        self.vectors.iter().map(|(path, _)| path.clone()).collect()
    }

    /// The path each ablated artifact was named by, in the order
    /// [`SteeringInputs::steering`] lists them.
    pub(in crate::cli) fn ablated_paths(&self) -> Vec<PathBuf> {
        self.ablated.iter().map(|(path, _, _)| path.clone()).collect()
    }
}

/// The flags that shape the logits before a token is drawn, beside
/// --temperature and --top-p; each leaves the logits as they are when left
/// out.
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct ShapingArgs {
    /// Draw only from the k most likely tokens.
    #[arg(long)]
    top_k: Option<usize>,
    /// Drop every token whose probability is below this share of the most
    /// likely one's, above 0 and at most 1.
    #[arg(long)]
    min_p: Option<f64>,
    /// Divide the positive logit of every token already in the prompt or
    /// the answer by this, and multiply a negative one; above 1 discourages
    /// repeats.
    #[arg(long)]
    repetition_penalty: Option<f32>,
    /// Lowered from a token's logit once per time the answer holds it.
    #[arg(long, allow_hyphen_values = true)]
    frequency_penalty: Option<f32>,
    /// Lowered from a token's logit once the answer holds it at all.
    #[arg(long, allow_hyphen_values = true)]
    presence_penalty: Option<f32>,
}

impl ShapingArgs {
    /// The shaping these flags ask for; a penalty left out lowers nothing.
    pub(in crate::cli) fn shaping(&self) -> ster::Shaping {
        ster::Shaping {
            top_k: self.top_k,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            // fallback: a frequency or presence penalty left out is zero, which lowers nothing.
            frequency_penalty: self.frequency_penalty.unwrap_or_default(),
            presence_penalty: self.presence_penalty.unwrap_or_default(),
        }
    }
}

/// The condition flags of `ster generate`: steering applies to a prompt's
/// answer only when the prompt's mean state at a layer points along a
/// condition direction past a threshold.
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct ConditionArgs {
    /// Steering artifact whose direction at --condition-layer is the
    /// condition read on each prompt before it is answered; steering applies
    /// to the answer only when it holds.
    #[arg(long, requires_all = ["condition_layer", "condition_threshold"])]
    condition: Option<PathBuf>,
    /// Layer the condition is read at; the condition artifact must carry it.
    #[arg(long, requires = "condition")]
    condition_layer: Option<usize>,
    /// Cosine similarity, from -1 to 1, that the mean of the prompt's states
    /// at the layer must be above for steering to apply.
    #[arg(long, requires = "condition", allow_hyphen_values = true)]
    condition_threshold: Option<f64>,
    /// Steer when the similarity is at most the threshold instead.
    #[arg(long, requires = "condition")]
    condition_below: bool,
}

/// The condition document and its settings, read and checked before a
/// weight is mapped.
pub(in crate::cli) struct ConditionInput {
    artifact: SteeringArtifact,
    layer: usize,
    threshold: f64,
    below: bool,
}

impl ConditionArgs {
    /// The condition named, its document read and its settings checked;
    /// `None` without --condition.
    pub(in crate::cli) fn read(&self) -> Result<Option<ConditionInput>> {
        let (Some(path), Some(layer), Some(threshold)) =
            (&self.condition, self.condition_layer, self.condition_threshold)
        else {
            return Ok(None);
        };
        let input = ConditionInput {
            artifact: SteeringArtifact::load(path)?,
            layer,
            threshold,
            below: self.condition_below,
        };
        input.condition().check()?;
        Ok(Some(input))
    }
}

impl ConditionInput {
    pub(in crate::cli) fn condition(&self) -> Condition<'_> {
        Condition {
            artifact: &self.artifact,
            layer: self.layer,
            threshold: self.threshold,
            below: self.below,
        }
    }
}

/// A condition reading as the answers and the progress stream record it.
pub(in crate::cli) fn reading_json(reading: &ConditionReading) -> dane::Value {
    dane::json!({
        "layer": reading.layer,
        "similarity": reading.similarity,
        "threshold": reading.threshold,
        "below": reading.below,
        "holds": reading.holds,
    })
}

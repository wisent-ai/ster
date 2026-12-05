//! Which positions of a text a read keeps: the last token's state (every
//! release before this setting read only that), the mean of every token's,
//! or the mean of the answer's tokens after a pair's prompt. How each fails
//! is `ster.vector.direction` (src/failures/workflow/layers_kept/direction.rs).

use wisent_errors::Fallible as Result;

use crate::{
    artifact::{ContrastivePair, SteeringArtifact},
    failures::{refuse, workflow::direction as causes},
    runtime::Runtime,
};

/// The positions a read keeps; the last token's by default, as every
/// release before this setting read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Position {
    #[default]
    Last,
    Mean,
    AnswerMean,
}

impl Position {
    /// Every spelling `--position` takes.
    pub const NAMES: [&'static str; 3] = ["last", "mean", "answer-mean"];

    pub fn parse(given: &str) -> Result<Self> {
        match given {
            "last" => Ok(Self::Last),
            "mean" => Ok(Self::Mean),
            "answer-mean" => Ok(Self::AnswerMean),
            _ => Err(refuse(&causes::POSITION_UNKNOWN, &[("given", given)])),
        }
    }

    /// A comma-separated list of positions, as `vector optimize --positions`
    /// takes it, each once, in the order given.
    pub fn parse_list(given: &str) -> Result<Vec<Self>> {
        let mut positions = Vec::new();
        for part in given.split(',').map(str::trim) {
            let position = Self::parse(part)?;
            if !positions.contains(&position) {
                positions.push(position);
            }
        }
        Ok(positions)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Last => "last",
            Self::Mean => "mean",
            Self::AnswerMean => "answer-mean",
        }
    }

    /// The positions `artifact` was fitted on, as its metadata records
    /// them; an artifact that records none was fitted on the last token.
    pub fn of(artifact: &SteeringArtifact) -> Result<Self> {
        match artifact.metadata.get("position") {
            Some(given) => Self::parse(given),
            None => Ok(Self::Last),
        }
    }

    /// Refuses `answer-mean` on a read of a prompt set, which holds no pair.
    pub fn check_pairless(self) -> Result<()> {
        if self == Self::AnswerMean {
            return Err(refuse(&causes::POSITION_PAIRLESS, &[]));
        }
        Ok(())
    }

    /// `text`'s states at `layers` kept at these positions, read as a prompt
    /// is read; `answer-mean` is refused here, a prompt set holding no pair.
    pub fn read_text(self, runtime: &Runtime, text: &str, layers: &[usize]) -> Result<Vec<(usize, Vec<f32>)>> {
        match self {
            Self::Last => runtime.activations(text, layers),
            Self::Mean => runtime.mean_activations(&runtime.encode_prompt(text)?, layers, 0),
            Self::AnswerMean => Err(refuse(&causes::POSITION_PAIRLESS, &[])),
        }
    }

    /// One side of `pair`, pair `index`, kept at these positions: the side
    /// read alone for `last` and `mean`, and for `answer-mean` the side as
    /// the answer to the pair's prompt — the user turn and the assistant's
    /// answer under a chat template, the prompt then the answer without
    /// one — averaged over the answer's tokens.
    pub fn read_side(
        self,
        runtime: &Runtime,
        pair: &ContrastivePair,
        index: usize,
        side: &str,
        layers: &[usize],
    ) -> Result<Vec<(usize, Vec<f32>)>> {
        match self {
            Self::Last | Self::Mean => self.read_text(runtime, side, layers),
            Self::AnswerMean => {
                let Some(prompt) = pair.prompt.as_deref() else {
                    return Err(refuse(&causes::POSITION_PROMPTLESS, &[("index", &index.to_string())]));
                };
                let (ids, boundary) = runtime.encode_example(None, prompt, side)?;
                runtime.mean_activations(&ids, layers, boundary)
            }
        }
    }
}

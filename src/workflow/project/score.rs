//! A text scored token by token along a direction (`docs/guide/steering/
//! geometry.md`, "Scoring a text token by token"): every token's state at one
//! layer projected onto the artifact's unit direction there.

use wisent_errors::Fallible as Result;
use dane::ToData;

use crate::failures::{refuse, workflow::project as causes};
use crate::model::SteeringPlan;
use crate::{Runtime, SteeringArtifact};

/// One token and its length along the direction.
#[derive(Debug, Clone, ToData)]
pub struct TokenScore {
    pub index: usize,
    pub id: u32,
    pub text: String,
    pub score: f64,
}

/// What `ster vector score` answers.
#[derive(Debug, Clone, ToData)]
pub struct ScoreReport {
    pub model: String,
    pub trait_name: String,
    pub layer: usize,
    pub tokens: Vec<TokenScore>,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
}

/// Refuses a text with no character but whitespace; `source` says where it
/// came from (`--input`, `--input-file notes.txt`, `the request's text`).
/// It reads no model, so a command checks it before loading one.
pub fn check_text(text: &str, source: &str) -> Result<()> {
    if text.trim().is_empty() {
        return Err(refuse(
            &causes::TEXT_BLANK,
            &[("source", source), ("bytes", &text.len().to_string())],
        ));
    }
    Ok(())
}

/// `text` read through `runtime` and each token's state at `layer`
/// projected onto `artifact`'s unit direction at that layer.
pub fn score(
    runtime: &Runtime,
    artifact: &SteeringArtifact,
    text: &str,
    layer: usize,
) -> Result<ScoreReport> {
    check_text(text, "the text given")?;
    let (direction, length) = direction_at(runtime, artifact, layer)?;
    let read = runtime.token_states(text, layer)?;
    let tokens: Vec<TokenScore> = read
        .states
        .iter()
        .enumerate()
        .map(|(index, state)| TokenScore {
            index,
            id: read.ids[index],
            text: read.texts[index].clone(),
            score: state
                .iter()
                .zip(&direction)
                .map(|(s, d)| f64::from(*s) * d)
                .sum::<f64>()
                / length,
        })
        .collect();
    let scores = tokens.iter().map(|token| token.score);
    let (min, max) = scores
        .clone()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), s| {
            (lo.min(s), hi.max(s))
        });
    let mean = scores.sum::<f64>() / tokens.len() as f64;
    Ok(ScoreReport {
        model: artifact.model.clone(),
        trait_name: artifact.trait_name.clone(),
        layer,
        tokens,
        min,
        max,
        mean,
    })
}

/// Refuses `artifact` as a direction to read at `layer` of `runtime`'s
/// model — another model's artifact, a layer it carries no vector at, a
/// direction of no length — before anything is sampled to read along it.
pub fn check_direction(runtime: &Runtime, artifact: &SteeringArtifact, layer: usize) -> Result<()> {
    direction_at(runtime, artifact, layer).map(|_| ())
}

/// `artifact`'s direction at `layer` and its length, refused when this
/// model cannot be steered by it, it carries no direction at that layer, or
/// the direction there has no length.
fn direction_at(runtime: &Runtime, artifact: &SteeringArtifact, layer: usize) -> Result<(Vec<f64>, f64)> {
    runtime.check_steering(artifact)?;
    let carried: Vec<String> = artifact
        .vectors
        .iter()
        .map(|vector| vector.layer.to_string())
        .collect();
    let carried = carried.join(", ");
    let layer_shown = layer.to_string();
    let at = [
        ("trait", artifact.trait_name.as_str()),
        ("layer", layer_shown.as_str()),
        ("carried", carried.as_str()),
    ];
    let Some(vector) = artifact.vectors.iter().find(|vector| vector.layer == layer) else {
        return Err(refuse(&causes::LAYER_UNCARRIED, &at));
    };
    let direction: Vec<f64> = vector
        .values
        .iter()
        .map(|&value| f64::from(value))
        .collect();
    let length = direction
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    if !length.is_normal() {
        let (length, width) = (length.to_string(), direction.len().to_string());
        let mut values = at.to_vec();
        values.extend([("length", length.as_str()), ("width", width.as_str())]);
        return Err(refuse(&causes::DIRECTION_LENGTHLESS, &values));
    }
    Ok((direction, length))
}

/// What `--monitor` answers of one answer: each of its tokens' length along
/// the direction as the steered model read it, and their least, greatest
/// and mean, absent for an answer of no token.
#[derive(Debug, Clone, ToData)]
pub struct MonitorReport {
    pub trait_name: String,
    pub layer: usize,
    pub tokens: Vec<TokenScore>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
}

/// Every token of `answer`, sampled after `prompt` under `plan`, read as
/// sampling read it and its state at `layer` projected onto `artifact`'s
/// unit direction there: the activation monitor of one answer.
pub fn monitor(
    runtime: &Runtime,
    artifact: &SteeringArtifact,
    layer: usize,
    (prompt, answer): (&[u32], &[u32]),
    plan: Option<&SteeringPlan>,
) -> Result<MonitorReport> {
    let (direction, length) = direction_at(runtime, artifact, layer)?;
    let states = runtime.answer_states(prompt, answer, plan, layer)?;
    let tokens = states
        .iter()
        .zip(answer)
        .enumerate()
        .map(|(index, (state, &id))| {
            Ok(TokenScore {
                index,
                id,
                text: runtime.piece(id)?,
                score: state.iter().zip(&direction).map(|(s, d)| f64::from(*s) * d).sum::<f64>() / length,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let scores: Vec<f64> = tokens.iter().map(|token| token.score).collect();
    let mean = (!scores.is_empty()).then(|| scores.iter().sum::<f64>() / scores.len() as f64);
    Ok(MonitorReport {
        trait_name: artifact.trait_name.clone(),
        layer,
        min: scores.iter().copied().reduce(f64::min),
        max: scores.iter().copied().reduce(f64::max),
        mean,
        tokens,
    })
}

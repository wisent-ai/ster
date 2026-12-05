//! A steering plan composed of everything a run asks of the residual
//! stream: artifacts added at a strength (one number, or one per layer),
//! directions written out (at the artifact's own layers, or one direction at
//! every layer), and the passes the plan applies to. How each fails is
//! `ster.runtime.steer` (src/failures/runtime/steer.rs).

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use wisent_errors::Fallible as Result;

use crate::{
    artifact::SteeringArtifact,
    failures::{
        refuse,
        runtime::steer::{
            ABLATE_LAYERS_MANY, SCOPE_UNKNOWN, STRENGTH_LAYER_ABSENT, STRENGTH_NOT_FINITE,
            STRENGTH_UNREADABLE, STRENGTHS_ZERO,
        },
    },
    model::{Scope, SteeringPlan},
};

use super::super::Runtime;

/// How strongly one artifact is added: one number for every layer it
/// carries, or a number per layer, the layers left out not steered.
#[derive(Debug, Clone, PartialEq)]
pub enum StrengthSpec {
    Uniform(f64),
    PerLayer(BTreeMap<usize, f64>),
}

impl From<f64> for StrengthSpec {
    fn from(strength: f64) -> Self {
        Self::Uniform(strength)
    }
}

impl StrengthSpec {
    /// `given` as `--strength` spells it: one number (`4`, `-1.5`, `inf`
    /// reads and is refused later as not finite) or `layer:strength` pairs
    /// separated by commas (`8:4,9:2`). A layer named twice keeps its last
    /// strength, as a flag given twice keeps its last value.
    pub fn parse(given: &str) -> Result<Self> {
        let unreadable = |part: &str| {
            refuse(&STRENGTH_UNREADABLE, &[("given", given), ("part", part)])
        };
        if !given.contains(':') {
            // discarded: the refusal names what was given, all the parse knew
            return given.trim().parse::<f64>().map(Self::Uniform).map_err(|_| unreadable(given));
        }
        let mut layers = BTreeMap::new();
        for part in given.split(',') {
            let Some((layer, strength)) = part.split_once(':') else {
                return Err(unreadable(part));
            };
            // discarded: the refusal names the part, all the parse knew
            let layer = layer.trim().parse::<usize>().map_err(|_| unreadable(part))?;
            let strength = strength.trim().parse::<f64>().map_err(|_| unreadable(part))?;
            layers.insert(layer, strength);
        }
        Ok(Self::PerLayer(layers))
    }

    /// The strength at `layer`, `None` when a per-layer strength leaves it out.
    pub fn at(&self, layer: usize) -> Option<f64> {
        match self {
            Self::Uniform(strength) => Some(*strength),
            Self::PerLayer(layers) => layers.get(&layer).copied(),
        }
    }

    /// Every strength this spells, in layer order.
    pub fn values(&self) -> Vec<f64> {
        match self {
            Self::Uniform(strength) => vec![*strength],
            Self::PerLayer(layers) => layers.values().copied().collect(),
        }
    }

    /// The spelling `parse` reads back to this strength.
    pub fn spell(&self) -> String {
        match self {
            Self::Uniform(strength) => strength.to_string(),
            Self::PerLayer(layers) => layers
                .iter()
                .map(|(layer, strength)| format!("{layer}:{strength}"))
                .collect::<Vec<_>>()
                .join(","),
        }
    }
}

/// Reads `--steer-positions`.
pub fn parse_scope(given: &str) -> Result<Scope> {
    Scope::parse(given).ok_or_else(|| {
        refuse(
            &SCOPE_UNKNOWN,
            &[("given", given), ("expected", &Scope::NAMES.join(", "))],
        )
    })
}

/// Where an ablated artifact's directions are written out: each at the
/// layer it was fitted at, or the one direction a one-layer artifact holds
/// at every layer of the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    Layers,
    Everywhere,
}

/// Everything one run asks a plan to do to the residual stream.
#[derive(Debug, Clone)]
pub struct Steering<'a> {
    pub parts: Vec<(&'a SteeringArtifact, StrengthSpec)>,
    pub ablations: Vec<(&'a SteeringArtifact, Reach)>,
    pub scope: Scope,
}

impl<'a> Steering<'a> {
    /// Artifacts added at one strength each, nothing ablated, every pass.
    pub fn added(parts: &[(&'a SteeringArtifact, f64)]) -> Self {
        Self {
            parts: parts
                .iter()
                .map(|(artifact, strength)| (*artifact, StrengthSpec::Uniform(*strength)))
                .collect(),
            ablations: Vec::new(),
            scope: Scope::All,
        }
    }
}

impl Runtime {
    /// The plan `steering` asks for: at each layer the sum of every part's
    /// vector times its strength there, the ablated directions written out
    /// first, kept to `steering.scope`. The plan's scale is the strength of
    /// largest magnitude and each vector is summed at its ratio to it, so the
    /// product the decoder adds is exactly that sum. `None` when nothing is
    /// added or ablated; refused when a strength is not finite, when every
    /// strength is zero, or when a per-layer strength names a layer its
    /// artifact lacks.
    pub fn steering_plan_composed(&self, steering: &Steering) -> Result<Option<SteeringPlan>> {
        let strengths: Vec<f64> = steering
            .parts
            .iter()
            .flat_map(|(_, strength)| strength.values())
            .collect();
        let named: Vec<String> = steering.parts.iter().map(|(_, strength)| strength.spell()).collect();
        let named = named.join(" --strength ");
        if let Some(bad) = strengths.iter().find(|strength| !strength.is_finite()) {
            return Err(refuse(
                &STRENGTH_NOT_FINITE,
                &[("strength", &bad.to_string()), ("strengths", &named)],
            ));
        }
        let scale = strengths
            .iter()
            .copied()
            .max_by(|left, right| left.abs().total_cmp(&right.abs()));
        if scale.is_some_and(|scale| !scale.is_normal()) {
            return Err(refuse(&STRENGTHS_ZERO, &[("strengths", &named)]));
        }
        let mut sums: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        if let Some(scale) = scale {
            for (artifact, strength) in &steering.parts {
                self.check_steering(artifact)?;
                check_layers_carried(artifact, strength)?;
                for vector in &artifact.vectors {
                    let Some(at) = strength.at(vector.layer) else {
                        continue;
                    };
                    let ratio = at / scale;
                    let scaled = vector.values.iter().map(|&value| f64::from(value) * ratio);
                    match sums.entry(vector.layer) {
                        Entry::Vacant(slot) => {
                            slot.insert(scaled.collect());
                        }
                        Entry::Occupied(mut slot) => {
                            slot.get_mut()
                                .iter_mut()
                                .zip(scaled)
                                .for_each(|(sum, part)| *sum += part);
                        }
                    }
                }
            }
        }
        let ablated = self.ablated_directions(&steering.ablations)?;
        let plan = match (scale, sums.is_empty(), ablated.is_empty()) {
            (Some(scale), false, _) => SteeringPlan::new(
                sums.into_iter().map(|(layer, values)| {
                    (layer, values.into_iter().map(|value| value as f32).collect())
                }),
                scale,
                self.hidden_size(),
                &self.device,
                self.dtype,
            )?
            .with_ablations(ablated, &self.device)?,
            // Directions of no length leave nothing to write out.
            (_, _, false) => match SteeringPlan::ablating(ablated, self.hidden_size(), &self.device)? {
                Some(plan) => plan,
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        Ok(Some(plan.with_scope(steering.scope)))
    }

    /// Each layer's directions to write out, read from every ablated
    /// artifact through the checks an added one passes.
    fn ablated_directions(
        &self,
        ablations: &[(&SteeringArtifact, Reach)],
    ) -> Result<BTreeMap<usize, Vec<Vec<f32>>>> {
        let mut directions: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
        for (artifact, reach) in ablations {
            self.check_steering(artifact)?;
            match reach {
                Reach::Layers => {
                    for vector in &artifact.vectors {
                        directions.entry(vector.layer).or_default().push(vector.values.clone());
                    }
                }
                Reach::Everywhere => {
                    let [vector] = artifact.vectors.as_slice() else {
                        return Err(refuse(
                            &ABLATE_LAYERS_MANY,
                            &[
                                ("trait_name", &artifact.trait_name),
                                ("count", &artifact.vectors.len().to_string()),
                                ("layers", &carried(artifact)),
                            ],
                        ));
                    };
                    for layer in 0..self.layer_count() {
                        directions.entry(layer).or_default().push(vector.values.clone());
                    }
                }
            }
        }
        Ok(directions)
    }
}

/// Refuses a per-layer strength naming a layer `artifact` carries no
/// vector at; a uniform strength names none.
fn check_layers_carried(artifact: &SteeringArtifact, strength: &StrengthSpec) -> Result<()> {
    let StrengthSpec::PerLayer(layers) = strength else {
        return Ok(());
    };
    for layer in layers.keys() {
        if !artifact.vectors.iter().any(|vector| vector.layer == *layer) {
            return Err(refuse(
                &STRENGTH_LAYER_ABSENT,
                &[
                    ("trait_name", &artifact.trait_name),
                    ("layer", &layer.to_string()),
                    ("layers", &carried(artifact)),
                ],
            ));
        }
    }
    Ok(())
}

/// The layers `artifact` carries, as a refusal names them.
pub(super) fn carried(artifact: &SteeringArtifact) -> String {
    artifact
        .vectors
        .iter()
        .map(|vector| vector.layer.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

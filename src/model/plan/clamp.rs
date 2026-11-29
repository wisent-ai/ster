//! A generation's projection clamp, held on every state each policy layer
//! writes, and the trace of what it did to each concept.

use std::collections::BTreeMap;

use wisent_errors::Fallible as Result;
use candle_core::{DType, Tensor};

use crate::cert::{Bounded, Concept, ConceptEntry, clamp_in_place, dot};
use crate::failures::cert::{STATE_NOT_FINITE, VECTOR_ZERO, WIDTH_MISMATCH};
use crate::failures::{refuse, refuse_candle};

/// What a generation's clamp did to one concept across every state it
/// clamped: the prompt's positions on the first forward pass and each
/// sampled token's position on every pass after it. A receipt records it as
/// the concept's numbers, so each is the worst case over those states.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClampTrace {
    /// The largest `<h, v>` on a state as its layer wrote it, before any
    /// clamp at that layer ran.
    pub raw_projection: f64,
    /// The largest `<h', v>` on a state once every clamp at its layer ran.
    pub clamped_projection: f64,
    /// Whether this concept's own clamp ran on any state.
    pub steered: bool,
    /// Whether every state's clamped projection stayed within
    /// `threshold + PROJECTION_EPS`.
    pub within_bound: bool,
    /// How many states the clamp read: positions, summed over every
    /// forward pass.
    pub states: usize,
}

impl ClampTrace {
    /// The trace of the first state the clamp read.
    pub fn first(step: Bounded) -> Self {
        Self {
            raw_projection: step.raw_projection,
            clamped_projection: step.clamped_projection,
            steered: step.steered,
            within_bound: step.within_bound,
            states: 1,
        }
    }

    /// `step`, the clamp of one more state, folded in: the larger of each
    /// projection, steered when any state was, within bound while every
    /// state is.
    pub fn observe(&mut self, step: Bounded) {
        self.raw_projection = self.raw_projection.max(step.raw_projection);
        self.clamped_projection = self.clamped_projection.max(step.clamped_projection);
        self.steered |= step.steered;
        self.within_bound &= step.within_bound;
        self.states += 1;
    }

    /// The numbers a receipt records for the concept.
    pub fn bounded(&self) -> Bounded {
        Bounded {
            raw_projection: self.raw_projection,
            clamped_projection: self.clamped_projection,
            steered: self.steered,
            within_bound: self.within_bound,
        }
    }
}

/// One layer's concepts in the policy's order, with each one's place in it.
#[derive(Debug, Clone)]
struct LayerClamp {
    concepts: Vec<Concept>,
    places: Vec<usize>,
}

/// A generation's projection clamp, beside the additive [`SteeringPlan`]:
/// every concept a policy bounds, held to its threshold on every state its
/// layer writes, at every position of every forward pass, and what that did
/// to each (`crate::cert::clamp_in_place` with `steer` true, the binary64
/// left fold of prawda's `concept_projection_clamp_v1`).
///
/// The decoder clamps after any steering vector at the same layer is added,
/// so the state the next layer reads is the bounded one, and every token the
/// generation samples was read off states clamped at every policy layer.
#[derive(Debug, Clone)]
pub struct ClampSession {
    layers: BTreeMap<usize, LayerClamp>,
    traces: Vec<Option<ClampTrace>>,
    hidden_size: usize,
    /// One widened state per clamped layer, refilled for every position
    /// rather than allocated for each.
    scratch: BTreeMap<usize, Vec<f64>>,
}

impl ClampSession {
    /// The clamp of `concepts`, in their order, on a residual stream
    /// `hidden_size` wide: refused when a vector is of another width or of
    /// zero length, since no projection onto it bounds anything. The caller
    /// refuses a layer the model lacks and a dtype below f32
    /// (`crate::cert::clamp_precision`).
    pub fn new(concepts: &[ConceptEntry], hidden_size: usize) -> Result<Self> {
        let mut layers: BTreeMap<usize, LayerClamp> = BTreeMap::new();
        for (place, entry) in concepts.iter().enumerate() {
            let layer = entry.layer.to_string();
            if entry.vector.len() != hidden_size {
                return Err(refuse(
                    &WIDTH_MISMATCH,
                    &[
                        ("concept", &entry.concept_id),
                        ("layer", &layer),
                        ("width", &hidden_size.to_string()),
                        ("vector_width", &entry.vector.len().to_string()),
                    ],
                ));
            }
            let concept = entry.concept();
            let squared_norm = dot(&concept.vector, &concept.vector);
            if squared_norm == 0.0 {
                return Err(refuse(
                    &VECTOR_ZERO,
                    &[
                        ("concept", &entry.concept_id),
                        ("layer", &layer),
                        ("norm", &squared_norm.to_string()),
                    ],
                ));
            }
            let at = layers.entry(entry.layer).or_insert_with(|| LayerClamp {
                concepts: Vec::new(),
                places: Vec::new(),
            });
            at.concepts.push(concept);
            at.places.push(place);
        }
        let scratch = layers
            .keys()
            .map(|&layer| (layer, Vec::with_capacity(hidden_size)))
            .collect();
        Ok(Self {
            layers,
            traces: vec![None; concepts.len()],
            hidden_size,
            scratch,
        })
    }

    /// The layers a concept is bounded at, ascending.
    pub fn layers(&self) -> Vec<usize> {
        self.layers.keys().copied().collect()
    }

    /// Clamps every position of `hidden`, `[batch, sequence, hidden_size]`
    /// as layer `layer` wrote it, and folds what each concept's clamp did
    /// into its trace. Each state is widened from f32 to f64 once, clamped
    /// in binary64, and rounded back to f32 only where a clamp ran. The
    /// clamped tensor, in `hidden`'s dtype and shape, or `None` when no
    /// concept is bounded at `layer` or no clamp ran, so the state stands.
    /// A state holding a value that is not finite is refused
    /// (`cert-state-not-finite`): no projection of it is a number.
    pub fn apply(&mut self, layer: usize, hidden: &Tensor) -> candle_core::Result<Option<Tensor>> {
        let Self {
            layers,
            traces,
            hidden_size,
            scratch,
        } = self;
        let Some(at) = layers.get(&layer) else {
            return Ok(None);
        };
        let width = *hidden_size;
        assert_eq!(
            hidden.dims().last(),
            Some(&width),
            "a clamp session is built for the residual stream it clamps"
        );
        let mut values = hidden.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let mut clamped_any = false;
        for row in values.chunks_exact_mut(width) {
            if let Some((position, value)) = row.iter().enumerate().find(|(_, value)| !value.is_finite()) {
                return Err(refuse_candle(
                    &STATE_NOT_FINITE,
                    &[
                        ("layer", &layer.to_string()),
                        ("position", &position.to_string()),
                        ("width", &row.len().to_string()),
                        ("value", &value.to_string()),
                    ],
                ));
            }
            let state = scratch
                .get_mut(&layer)
                .expect("every clamped layer keeps a scratch state");
            state.clear();
            state.extend(row.iter().map(|&value| f64::from(value)));
            let bounded = clamp_in_place(scratch, &at.concepts, true);
            let mut steered = false;
            for (&place, &step) in at.places.iter().zip(&bounded) {
                steered |= step.steered;
                match &mut traces[place] {
                    Some(trace) => trace.observe(step),
                    slot => *slot = Some(ClampTrace::first(step)),
                }
            }
            if steered {
                for (value, &clamped) in row.iter_mut().zip(&scratch[&layer]) {
                    // Rounded to nearest, IEEE 754's narrowing of binary64
                    // to binary32.
                    *value = clamped as f32;
                }
                clamped_any = true;
            }
        }
        if !clamped_any {
            return Ok(None);
        }
        Tensor::from_vec(values, hidden.dims(), hidden.device())?
            .to_dtype(hidden.dtype())
            .map(Some)
    }

    /// Each concept's trace in the policy's order, once every concept's
    /// layer was clamped at least once; `None` before the first forward
    /// pass.
    pub fn traces(&self) -> Option<Vec<ClampTrace>> {
        self.traces.iter().copied().collect()
    }
}

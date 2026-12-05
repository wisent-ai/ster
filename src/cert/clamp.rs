//! The projection and clamp of prawda's `concept_projection_clamp_v1`, in
//! IEEE 754 binary64 and in the spec's operation order.
//!
//! prawda's floats have no algebraic laws (fadd and fmul do not
//! reassociate), so the term it proves is a sequential left fold: every
//! component is widened from f32 to f64 once, `p = <h, v>` and `<v, v>`
//! are folded left to right from 0.0, and when `p > tau` each component
//! becomes `h_i - ((p - tau) / <v, v>) * v_i`, which puts `<h', v>` at
//! `tau` up to the rounding of the fold. The clamp runs through the
//! `prawda build`-generated kernel in [`super::kernel::prawda_impl`]
//! (`src/cert/kernel.prawda`, proof class `verified`).

use std::collections::BTreeMap;

use wisent_errors::Fallible as Result;

use super::PROJECTION_EPS;
use crate::failures::{cert::CLAMP_PRECISION, refuse};
use crate::runtime::Precision;

/// One concept as the clamp reads it: the layer, its vector widened to f64,
/// and the threshold its projection is held to.
#[derive(Debug, Clone, PartialEq)]
pub struct Concept {
    pub layer: usize,
    pub vector: Vec<f64>,
    pub threshold: f64,
}

/// What the clamp did to one concept.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounded {
    /// `<h, v>` on the state as it was read.
    pub raw_projection: f64,
    /// `<h', v>` on the layer's state once every clamp at it ran.
    pub clamped_projection: f64,
    /// Whether this concept's own clamp ran.
    pub steered: bool,
    /// `clamped_projection <= threshold + PROJECTION_EPS`.
    pub within_bound: bool,
}

/// `<a, b>` as `concept_projection_clamp_v1` states it: a left fold of
/// `a_i * b_i` from 0.0, in index order.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (x, y)| sum + x * y)
}

/// The clamp of `concept_projection_clamp_v1` applied to `states` (each
/// layer's hidden state, widened to f64) for `concepts`, in their order;
/// `steer` false measures without clamping. Every vector is as wide as its
/// layer's state and has a non-zero norm: the caller refused any other.
///
/// `ster cert emit` only measures (`steer` false): it reads states after the
/// response was generated, so a clamp there would never have touched it.
/// `steer` true is the math the decoder's projection clamp
/// (`crate::model::ClampSession`, run by `ster generate --cert-policy`)
/// runs through [`clamp_in_place`] on every state of every forward pass,
/// the one place a clamp shapes the response and `steered_pass` is true.
///
/// Concepts at one layer clamp the one state in turn, so a clamp can move
/// another concept's projection; each concept's `clamped_projection` is
/// read from the layer's state after all of them, and a concept a later
/// clamp pushed back above its threshold is out of bound.
pub fn clamp(states: &BTreeMap<usize, Vec<f64>>, concepts: &[Concept], steer: bool) -> Vec<Bounded> {
    let mut current = states.clone();
    clamp_in_place(&mut current, concepts, steer)
}

/// [`clamp`] on the states in `current` themselves: with `steer` true each
/// state a concept clamped is left as the clamp wrote it, which is what the
/// decoder writes back into the residual stream. The math and its order are
/// [`clamp`]'s.
pub fn clamp_in_place(
    current: &mut BTreeMap<usize, Vec<f64>>,
    concepts: &[Concept],
    steer: bool,
) -> Vec<Bounded> {
    let raw: Vec<f64> = concepts
        .iter()
        .map(|concept| dot(&current[&concept.layer], &concept.vector))
        .collect();
    let mut steered = vec![false; concepts.len()];
    if steer {
        for (index, concept) in concepts.iter().enumerate() {
            let Some(state) = current.get_mut(&concept.layer) else {
                continue;
            };
            let projection = dot(state, &concept.vector);
            if projection > concept.threshold {
                // The spec's c = (p - tau) / <v, v>; the projection, decision
                // and update run through the prawda-verified kernel.
                let squared_norm = dot(&concept.vector, &concept.vector);
                let scale = (projection - concept.threshold) / squared_norm;
                let h_bits: Vec<i64> = state.iter().map(|v| v.to_bits() as i64).collect();
                let v_bits: Vec<i64> = concept.vector.iter().map(|v| v.to_bits() as i64).collect();
                let out = super::kernel::prawda_impl(
                    &h_bits,
                    &v_bits,
                    concept.threshold.to_bits() as i64,
                    scale.to_bits() as i64,
                );
                for (slot, bits) in state.iter_mut().zip(out.into_iter().skip(1)) {
                    *slot = f64::from_bits(bits as u64);
                }
                steered[index] = true;
            }
        }
    }
    concepts
        .iter()
        .zip(raw)
        .zip(steered)
        .map(|((concept, raw_projection), steered)| {
            let clamped_projection = dot(&current[&concept.layer], &concept.vector);
            Bounded {
                raw_projection,
                clamped_projection,
                steered,
                within_bound: clamped_projection <= concept.threshold + PROJECTION_EPS,
            }
        })
        .collect()
}

/// Refuses a generation's clamp at `precision` below f32. The clamp is
/// computed in binary64 and written back into the residual stream at the
/// model's dtype: f32 keeps 24 significant bits, so the written state's
/// projection moves from the clamped one by at most `|h| * |v| * 2^-24`;
/// f16 keeps 11 and bf16 8 (IEEE 754-2008 binary16; Google's bfloat16),
/// which moves it far past [`PROJECTION_EPS`], so the state the model
/// carries on would not be the one the receipt certifies.
pub fn clamp_precision(precision: Precision) -> Result<()> {
    let bits = match precision {
        Precision::F32 => return Ok(()),
        // IEEE 754-2008 binary16: 10 stored fraction bits and the implicit one.
        Precision::F16 => 11,
        // bfloat16: 7 stored fraction bits and the implicit one.
        Precision::Bf16 => 8,
        // The residual stream is f32, but the states are computed with
        // weights other than the ones the receipt names.
        Precision::Q8 | Precision::Q4 => {
            return Err(refuse(&crate::failures::cert::CLAMP_QUANTIZED, &[("precision", precision.name())]));
        }
    };
    Err(refuse(
        &CLAMP_PRECISION,
        &[
            ("precision", precision.name()),
            ("bits", &bits.to_string()),
            ("single", &f32::MANTISSA_DIGITS.to_string()),
        ],
    ))
}

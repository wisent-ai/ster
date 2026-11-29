//! A steering plan, a generation's projection clamp, and what one forward
//! pass returns.

use std::collections::BTreeMap;

use wisent_errors::Fallible as Result;
use candle_core::{DType, Device, Tensor};

use crate::failures::refuse;

mod clamp;
mod output;

pub use clamp::{ClampSession, ClampTrace};
pub use output::ForwardOutput;

/// Which passes of a generation a plan steers: every pass, only the
/// prompt's (the states of the tokens the caller wrote), or only the passes
/// after it (the states of the tokens the model samples). The prompt's pass
/// is the one whose last position draws the first sampled token, so a plan
/// scoped to generated tokens leaves that first draw unsteered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    All,
    Prompt,
    Generated,
}

impl Scope {
    /// Every spelling `--steer-positions` takes, in the order a refusal
    /// names them.
    pub const NAMES: [&'static str; 3] = ["all", "prompt", "generated"];

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "all" => Some(Self::All),
            "prompt" => Some(Self::Prompt),
            "generated" => Some(Self::Generated),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Prompt => "prompt",
            Self::Generated => "generated",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SteeringPlan {
    vectors: BTreeMap<usize, Tensor>,
    pub(super) strength: f64,
    pub(super) hidden_size: usize,
    /// Per layer, the orthonormal rows `[k, hidden]` (f32) whose span is
    /// written out of the state there before any vector is added.
    ablations: BTreeMap<usize, Tensor>,
    /// Per layer, a learned low-rank edit of the state ([`Edit`]), applied
    /// after the ablation and before the vector.
    edits: BTreeMap<usize, Edit>,
    scope: Scope,
}

/// A representation edit (DiReFT, Wu et al., arXiv 2404.03592): every
/// state `h` at its layer becomes `h + upᵀ (down · h + bias)`, `down` and
/// `up` `[rank, hidden]`, `bias` `[rank]` — a rank-`rank` affine map added
/// to the state, learned by `ster tune reft`. The tensors may be variables,
/// so a loss over the pass reaches them.
#[derive(Debug, Clone)]
pub struct Edit {
    pub down: Tensor,
    pub up: Tensor,
    pub bias: Tensor,
}

/// Every plan is built from vectors `Runtime::check_steering` or BiPO's own
/// variable already fitted to the model: at least one vector or ablated
/// direction, each as wide as the residual stream. Another shape is a defect
/// of the caller.
const FITTED: &str = "a steering plan holds at least one vector or ablated direction as wide as the residual stream";

impl SteeringPlan {
    pub fn new(
        vectors: impl IntoIterator<Item = (usize, Vec<f32>)>,
        strength: f64,
        hidden_size: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let mut tensors = BTreeMap::new();
        for (layer, values) in vectors {
            assert_eq!(values.len(), hidden_size, "{FITTED}");
            let tensor = Tensor::from_vec(values, hidden_size, device)?.to_dtype(dtype)?;
            tensors.insert(layer, tensor);
        }
        assert!(!tensors.is_empty(), "{FITTED}");
        Ok(Self {
            vectors: tensors,
            strength,
            hidden_size,
            ablations: BTreeMap::new(),
            edits: BTreeMap::new(),
            scope: Scope::All,
        })
    }

    /// A plan that adds nothing and only writes `directions` out of the
    /// state at their layers ([`SteeringPlan::with_ablations`]); `None` when
    /// every direction is of no length, so nothing would be written out.
    pub fn ablating(
        directions: BTreeMap<usize, Vec<Vec<f32>>>,
        hidden_size: usize,
        device: &Device,
    ) -> Result<Option<Self>> {
        let plan = Self {
            vectors: BTreeMap::new(),
            strength: 0.0,
            hidden_size,
            ablations: BTreeMap::new(),
            edits: BTreeMap::new(),
            scope: Scope::All,
        };
        let plan = plan.with_ablations(directions, device)?;
        Ok((!plan.ablations.is_empty()).then_some(plan))
    }

    /// This plan also writing each layer's `directions` out of the state
    /// there: the state's projection on their span is subtracted before any
    /// vector is added, so the model reads nothing along them at that layer.
    /// The directions are orthonormalized (Gram-Schmidt, in f64) so two
    /// that overlap are removed once; one that adds no new direction to the
    /// ones before it at its layer is dropped.
    pub fn with_ablations(
        mut self,
        directions: BTreeMap<usize, Vec<Vec<f32>>>,
        device: &Device,
    ) -> Result<Self> {
        for (layer, rows) in directions {
            let mut basis: Vec<Vec<f64>> = Vec::new();
            for row in rows {
                assert_eq!(row.len(), self.hidden_size, "{FITTED}");
                let mut next: Vec<f64> = row.iter().copied().map(f64::from).collect();
                for kept in &basis {
                    let along: f64 = next.iter().zip(kept).map(|(a, b)| a * b).sum();
                    next.iter_mut().zip(kept).for_each(|(a, b)| *a -= along * b);
                }
                let norm = next.iter().map(|value| value * value).sum::<f64>().sqrt();
                // A row whose remainder is below f32's resolution of a unit
                // vector adds no direction the basis does not already span.
                if norm > f64::from(f32::EPSILON) {
                    next.iter_mut().for_each(|value| *value /= norm);
                    basis.push(next);
                }
            }
            if basis.is_empty() {
                continue;
            }
            let rows = basis.len();
            let flat: Vec<f32> = basis.into_iter().flatten().map(|value| value as f32).collect();
            let tensor = Tensor::from_vec(flat, (rows, self.hidden_size), device)?;
            self.ablations.insert(layer, tensor);
        }
        Ok(self)
    }

    /// This plan steering only the passes `scope` names.
    pub fn with_scope(mut self, scope: Scope) -> Self {
        self.scope = scope;
        self
    }

    pub fn scope(&self) -> Scope {
        self.scope
    }

    /// This plan when it steers a pass that is the prompt's (`prompt`) or
    /// one after it, and `None` when its scope leaves that pass alone.
    pub fn for_pass(&self, prompt: bool) -> Option<&Self> {
        match (self.scope, prompt) {
            (Scope::All, _) | (Scope::Prompt, true) | (Scope::Generated, false) => Some(self),
            _ => None,
        }
    }

    /// The layers this plan adds a vector at, writes a direction out of, or
    /// edits.
    pub fn layers(&self) -> Vec<usize> {
        let mut layers: Vec<usize> =
            self.vectors.keys().chain(self.ablations.keys()).chain(self.edits.keys()).copied().collect();
        layers.sort_unstable();
        layers.dedup();
        layers
    }

    /// A plan that only edits the states at `edits`' layers
    /// ([`SteeringPlan::with_edits`]), every pass.
    pub fn editing(edits: BTreeMap<usize, Edit>, hidden_size: usize, dtype: DType) -> Result<Self> {
        assert!(!edits.is_empty(), "{FITTED}");
        Self {
            vectors: BTreeMap::new(),
            strength: 0.0,
            hidden_size,
            ablations: BTreeMap::new(),
            edits: BTreeMap::new(),
            scope: Scope::All,
        }
        .with_edits(edits, dtype)
    }

    /// This plan also editing each layer of `edits` ([`Edit`]), its tensors
    /// cast to the model's `dtype` — a cast that records a backward node, so
    /// a loss reaches an edit built over variables.
    pub fn with_edits(mut self, edits: BTreeMap<usize, Edit>, dtype: DType) -> Result<Self> {
        for (layer, edit) in edits {
            let rank = edit.down.dim(0)?;
            assert!(
                edit.down.dims() == [rank, self.hidden_size]
                    && edit.up.dims() == [rank, self.hidden_size]
                    && edit.bias.dims() == [rank],
                "{FITTED}"
            );
            self.edits.insert(
                layer,
                Edit { down: edit.down.to_dtype(dtype)?, up: edit.up.to_dtype(dtype)?, bias: edit.bias.to_dtype(dtype)? },
            );
        }
        Ok(self)
    }

    /// A plan over tensors the caller already holds, cast to the model's
    /// `dtype`. The cast and the decoder's `vector * strength` both record
    /// backward nodes, so a plan built over a trainable variable carries the
    /// loss's gradient back to it — which is what a steering vector learned
    /// by optimization (`ster tune bipo`) needs and `new`'s copy of plain
    /// values cannot give.
    pub fn from_tensors(
        vectors: impl IntoIterator<Item = (usize, Tensor)>,
        strength: f64,
        hidden_size: usize,
        dtype: DType,
    ) -> Result<Self> {
        let mut tensors = BTreeMap::new();
        for (layer, tensor) in vectors {
            assert_eq!(tensor.dims(), [hidden_size], "{FITTED}");
            tensors.insert(layer, tensor.to_dtype(dtype)?);
        }
        assert!(!tensors.is_empty(), "{FITTED}");
        Ok(Self {
            vectors: tensors,
            strength,
            hidden_size,
            ablations: BTreeMap::new(),
            edits: BTreeMap::new(),
            scope: Scope::All,
        })
    }

    pub(super) fn vector(&self, layer: usize) -> Option<&Tensor> {
        self.vectors.get(&layer)
    }

    /// `hidden` (`[.., hidden]`) with this plan's ablated span at `layer`
    /// written out of every position, computed in f32 and returned in
    /// `hidden`'s dtype; `None` when nothing is ablated there.
    pub(super) fn ablate(&self, layer: usize, hidden: &Tensor) -> candle_core::Result<Option<Tensor>> {
        let Some(basis) = self.ablations.get(&layer) else {
            return Ok(None);
        };
        let dtype = hidden.dtype();
        let wide = hidden.to_dtype(DType::F32)?;
        let basis = basis.to_device(wide.device())?;
        // The coordinates of each state on the orthonormal rows, then the
        // part of the state those coordinates rebuild.
        let coordinates = wide.broadcast_matmul(&basis.t()?)?;
        let along = coordinates.broadcast_matmul(&basis)?;
        Ok(Some((wide - along)?.to_dtype(dtype)?))
    }

    /// `hidden` (`[.., hidden]`) with this plan's edit at `layer` applied
    /// to every position, `h + upᵀ (down · h + bias)`; `None` when nothing
    /// is edited there.
    pub(super) fn edit(&self, layer: usize, hidden: &Tensor) -> candle_core::Result<Option<Tensor>> {
        let Some(edit) = self.edits.get(&layer) else {
            return Ok(None);
        };
        let device = hidden.device();
        let (down, up, bias) =
            (edit.down.to_device(device)?, edit.up.to_device(device)?, edit.bias.to_device(device)?);
        let low = hidden.broadcast_matmul(&down.t()?)?.broadcast_add(&bias)?;
        let moved = low.broadcast_matmul(&up)?;
        Ok(Some((hidden + moved)?))
    }
}

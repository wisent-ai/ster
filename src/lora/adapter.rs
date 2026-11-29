//! The live weights: one low-rank pair per projection, the draw that fills
//! them, and the set a forward pass looks them up in.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError};

use wisent_errors::Fallible as Result;
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::{Init, Linear, VarMap};
use rand::{Rng, SeedableRng, rngs::StdRng};

use super::{Spec, Target, VisionSite, Widths, artifact::Artifact};
use crate::failures::tune::run::unallocatable;

/// `count` draws from a normal distribution with mean zero and the given
/// standard deviation, taken from `rng` so the sequence is the seed's.
///
/// Box-Muller rather than a distribution crate: two uniforms make one normal
/// pair with no dependency; the adapter draw and a representation edit's
/// (`ster tune reft`) are the places Ster needs a Gaussian.
pub(crate) fn normal_draw(rng: &mut StdRng, count: usize, stdev: f64) -> Vec<f32> {
    let mut values = Vec::with_capacity(count);
    while values.len() < count {
        // `f64::ln` of zero is negative infinity, so the first uniform is
        // pulled into (0, 1] before the logarithm sees it.
        let first: f64 = 1.0 - rng.random::<f64>();
        let second: f64 = rng.random::<f64>();
        let radius = (-2.0 * first.ln()).sqrt();
        let angle = std::f64::consts::TAU * second;
        values.push((stdev * radius * angle.cos()) as f32);
        if values.len() < count {
            values.push((stdev * radius * angle.sin()) as f32);
        }
    }
    values
}

/// One low-rank pair. `b` starts at zero so an untrained adapter is the identity.
#[derive(Debug, Clone)]
pub struct Adapter {
    pub a: Tensor,
    pub b: Tensor,
    pub scale: f64,
    /// The per-output magnitude of a weight-decomposed (DoRA) adapter, absent
    /// on a plain one.
    pub magnitude: Option<Magnitude>,
}

/// DoRA's magnitude vector `m` (Liu et al., arXiv 2402.09353): one length per
/// output row, which the adapted weight `W + scale·B·A` is rescaled to, row by
/// row, after its direction is normalized.
///
/// A fresh run cannot start it at `‖W‖` where it is drawn, because the base
/// weights are mapped by the decoder built after the adapters. It is
/// registered at zero instead and set to the row lengths of the adapted
/// weight the first time a pass reads it, when `B` is still zero and so the
/// adapted weight is `W` itself: the first pass is the base model's, exactly
/// as a plain adapter's is. A vector that is not all zero when first read —
/// a resumed run's, restored from its checkpoint — is left as it is.
#[derive(Debug, Clone)]
pub struct Magnitude {
    /// The `[outputs]` lengths, the registered variable's tensor on a trained
    /// run so gradients reach it.
    pub vector: Tensor,
    /// The variable `vector` is, on a fresh run; `None` on a loaded artifact,
    /// whose vector is already seeded.
    variable: Option<Var>,
    /// Set once the vector has been checked (and seeded if still zero).
    seeded: Arc<AtomicBool>,
}

impl Magnitude {
    /// A trained magnitude read from an artifact, frozen and already seeded.
    pub fn frozen(vector: Tensor) -> Self {
        Self { vector, variable: None, seeded: Arc::new(AtomicBool::new(true)) }
    }

    /// Sets a fresh vector to `lengths`, the adapted weight's row lengths,
    /// unless it already holds a trained one. Runs its check once.
    fn seed(&self, lengths: &Tensor) -> candle_core::Result<()> {
        if self.seeded.load(Ordering::Acquire) {
            return Ok(());
        }
        if let Some(variable) = &self.variable {
            let held = variable.as_tensor().to_dtype(DType::F32)?.abs()?.sum_all()?.to_scalar::<f32>()?;
            if held == 0.0 {
                variable.set(&lengths.to_dtype(variable.dtype())?.to_device(variable.device())?)?;
            }
        }
        self.seeded.store(true, Ordering::Release);
        Ok(())
    }
}

impl Adapter {
    /// The on-disk names of the two factors. This string is the artifact's contract.
    pub fn tensor_names(layer: usize, target: Target) -> (String, String) {
        let target = target.name();
        (
            format!("layers.{layer}.{target}.a"),
            format!("layers.{layer}.{target}.b"),
        )
    }

    /// The on-disk name of a weight-decomposed adapter's magnitude vector.
    pub fn magnitude_name(layer: usize, target: Target) -> String {
        format!("layers.{layer}.{target}.magnitude", target = target.name())
    }

    /// The adapted projection of `xs`, given `projected`, the base
    /// projection's own output `base(xs)`.
    ///
    /// A plain adapter adds its update. A weight-decomposed one rescales each
    /// output row of `W + scale·B·A` to its magnitude: the output is
    /// `bias + (m / ‖W + scale·B·A‖) ⊙ (W·x + scale·B·A·x)`, the bias left
    /// unscaled as PEFT leaves it. The row lengths are detached from the
    /// graph, as the DoRA paper (section 4.3) and PEFT do, so the dense
    /// `out × in` sum is built once per pass and never differentiated.
    pub fn apply(&self, base: &Linear, projected: Tensor, xs: &Tensor) -> candle_core::Result<Tensor> {
        let delta = self.forward(xs)?;
        let Some(magnitude) = &self.magnitude else {
            return projected + delta;
        };
        let weight = base.weight().detach().to_dtype(DType::F32)?;
        let a = self.a.detach().to_device(weight.device())?.to_dtype(DType::F32)?;
        let b = self.b.detach().to_device(weight.device())?.to_dtype(DType::F32)?;
        let adapted = (weight + (b.matmul(&a)? * self.scale)?)?;
        let lengths = adapted.sqr()?.sum(1)?.sqrt()?;
        magnitude.seed(&lengths)?;
        let factor = magnitude
            .vector
            .to_device(xs.device())?
            .to_dtype(DType::F32)?
            .div(&lengths.to_device(xs.device())?)?
            .to_dtype(projected.dtype())?;
        let unbiased = match base.bias() {
            Some(bias) => projected.broadcast_sub(bias)?,
            None => projected,
        };
        let scaled = (unbiased + delta)?.broadcast_mul(&factor)?;
        match base.bias() {
            Some(bias) => scaled.broadcast_add(bias),
            None => Ok(scaled),
        }
    }

    /// The low-rank update for `xs`, shaped `[batch, sequence, in]`.
    ///
    /// The two matmuls run in the order `x -> rank -> out`, so the widest thing
    /// ever allocated is `[batch * sequence, rank]`; folding `a` into `b` first
    /// would build the dense `out x in` matrix this whole scheme exists to avoid.
    /// The factors are cast to `xs`'s dtype and device rather than the reverse:
    /// an artifact trained in F32 may be attached to a model running in another
    /// dtype, and moving `rank * width` values is orders of magnitude cheaper
    /// than moving the activation. Both casts are a plain `clone` when they
    /// already agree, which is the training case, and a clone keeps the tensor
    /// id, so the gradient still reaches the registered variable.
    pub fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        let (batch, sequence, width) = xs.dims3()?;
        let a = self.a.to_device(xs.device())?.to_dtype(xs.dtype())?;
        let b = self.b.to_device(xs.device())?.to_dtype(xs.dtype())?;
        let outputs = b.dim(0)?;
        // Flattening the batch away turns the update into two plain 2-D matmuls.
        // The width comes from `xs`, not from `a`, so a factor that does not fit
        // this projection fails in the matmul with a shape error that names both
        // operands instead of silently reinterpreting the activation.
        let flat = xs.reshape((batch * sequence, width))?;
        let low = flat.matmul(&a.t()?)?;
        let full = low.matmul(&b.t()?)?;
        (full * self.scale)?.reshape((batch, sequence, outputs))
    }
}

/// Adapters for the whole model, keyed by (layer, target), and the image
/// path's keyed by the module they adapt.
#[derive(Debug, Clone, Default)]
pub struct Adapters {
    entries: BTreeMap<(usize, Target), Adapter>,
    vision: BTreeMap<String, Adapter>,
}

impl Adapters {
    pub fn get(&self, layer: usize, target: Target) -> Option<&Adapter> {
        self.entries.get(&(layer, target))
    }

    /// The adapter on the vision module `module`, if one sits there.
    pub fn vision(&self, module: &str) -> Option<&Adapter> {
        self.vision.get(module)
    }

    /// Every vision module that carries an adapter, in order.
    pub fn vision_modules(&self) -> Vec<String> {
        self.vision.keys().cloned().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How many `(layer, target)` sites carry an adapter.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// The factors under their on-disk names, ready to become an [`Artifact`].
    ///
    /// Building the map here rather than at the call site keeps the naming
    /// contract in one place: nothing outside this module has to know that a
    /// tensor is called `layers.{layer}.{target}.a`.
    pub fn tensors(&self) -> BTreeMap<String, Tensor> {
        let mut tensors = BTreeMap::new();
        for ((layer, target), adapter) in &self.entries {
            let (a_name, b_name) = Adapter::tensor_names(*layer, *target);
            tensors.insert(a_name, adapter.a.clone());
            tensors.insert(b_name, adapter.b.clone());
            if let Some(magnitude) = &adapter.magnitude {
                tensors.insert(Adapter::magnitude_name(*layer, *target), magnitude.vector.clone());
            }
        }
        for (module, adapter) in &self.vision {
            let (a_name, b_name) = VisionSite::tensor_names(module);
            tensors.insert(a_name, adapter.a.clone());
            tensors.insert(b_name, adapter.b.clone());
            if let Some(magnitude) = &adapter.magnitude {
                tensors.insert(VisionSite::magnitude_name(module), magnitude.vector.clone());
            }
        }
        tensors
    }

    /// Frozen adapters read from an artifact, for inference.
    ///
    /// Nothing here touches a [`VarMap`]: these tensors are constants attached to
    /// a forward pass, and generation must not be able to change them.
    pub fn from_artifact(artifact: &Artifact, device: &Device, dtype: DType) -> Result<Self> {
        artifact.validate()?;
        let scale = artifact.scale();
        // `artifact.validate()?` above runs `let a = self.tensor(&a_name)?;
        // let b = self.tensor(&b_name)?;` for every layer and target and every
        // vision module, refusing a missing one as TENSOR_ABSENT.
        let placed = |name: &str| {
            let tensor = artifact
                .tensors
                .get(name)
                .expect("a validated artifact holds every factor it names");
            tensor
                .to_device(device)
                .and_then(|tensor| tensor.to_dtype(dtype))
                .map_err(|error| unallocatable(name, tensor.dims(), error))
        };
        let mut entries = BTreeMap::new();
        for layer in &artifact.layers {
            for target in &artifact.targets {
                let (a_name, b_name) = Adapter::tensor_names(*layer, *target);
                let (a, b) = (placed(&a_name)?, placed(&b_name)?);
                let magnitude = match artifact.decomposed {
                    true => Some(Magnitude::frozen(placed(&Adapter::magnitude_name(*layer, *target))?)),
                    false => None,
                };
                entries.insert((*layer, *target), Adapter { a, b, scale, magnitude });
            }
        }
        let mut vision = BTreeMap::new();
        for module in &artifact.vision_modules {
            let (a_name, b_name) = VisionSite::tensor_names(module);
            let (a, b) = (placed(&a_name)?, placed(&b_name)?);
            let magnitude = match artifact.decomposed {
                true => Some(Magnitude::frozen(placed(&VisionSite::magnitude_name(module))?)),
                false => None,
            };
            vision.insert(module.clone(), Adapter { a, b, scale, magnitude });
        }
        Ok(Self { entries, vision })
    }
}

mod drawing;

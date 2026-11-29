//! A frozen base held quantized (`--precision q8` or `q4`): every decoder
//! projection's weight read from the checkpoint is quantized to Q8_0 or
//! Q4_0 blocks as it is mapped, the full-precision tensor dropped, and the
//! decoder handed a placeholder of the weight's shape that holds one value.
//! Every projection reaches its weight through [`projected`], which finds
//! the quantized blocks by the placeholder's identity and multiplies by
//! their dequantization — the way a split or sharded projection is found by
//! its hook — so the activations, the adapters and every other weight stay
//! at f32 while the projections' weights take a quarter (Q8_0) or an eighth
//! (Q4_0, plus one f16 scale per 32 values) of their f32 memory at rest.
//!
//! This is QLoRA's split (Dettmers et al., arXiv 2305.14314) over Ggml's
//! block formats rather than NF4: adapters train at f32 against a frozen
//! base whose weights are quantized. A projection's dequantized weight lives
//! while its pass needs it — through the backward pass of a differentiable
//! one, so a training step's peak still holds each projection's weight at
//! f32 between its forward and its backward unless activation checkpointing
//! recomputes the layer. A weight whose input width is not a whole number of
//! blocks is kept at f32, and said.
//!
//! Quantized blocks are held in host memory; on an accelerator each pass
//! uploads the dequantized weight it multiplies by. A process keeps every
//! quantized base it loaded until it exits.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Shape, Tensor, TensorId};
use candle_nn::{Init, Linear, VarBuilder, var_builder::SimpleBackend};

use crate::distributed::product;
use crate::model::{Architecture, ExpertLayout, QkvLayout};

/// Every quantized weight, by the placeholder the decoder holds for it.
static HELD: LazyLock<Mutex<HashMap<TensorId, Arc<QTensor>>>> = LazyLock::new(Default::default);

/// Whether any weight was quantized in this process.
static QUANTIZED: AtomicBool = AtomicBool::new(false);

/// `base` applied to `input` with its quantized weight, when it has one.
pub(crate) fn projected(base: &Linear, input: &Tensor) -> candle_core::Result<Option<Tensor>> {
    if !QUANTIZED.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let Some(blocks) = held(base) else { return Ok(None) };
    let weight = blocks.dequantize(input.device())?.to_dtype(input.dtype())?;
    let output = product(input, &weight)?;
    match base.bias() {
        Some(bias) => output.broadcast_add(bias).map(Some),
        None => Ok(Some(output)),
    }
}

/// The quantized blocks `base`'s placeholder stands for.
fn held(base: &Linear) -> Option<Arc<QTensor>> {
    // fallback: a poisoned lock only says another thread panicked holding it.
    HELD.lock().unwrap_or_else(PoisonError::into_inner).get(&base.weight().id()).cloned()
}

/// `base`'s weight as the projection multiplies by it: the dequantized
/// blocks of a quantized one, the weight itself otherwise.
pub(crate) fn weight(base: &Linear) -> candle_core::Result<Tensor> {
    if QUANTIZED.load(Ordering::Relaxed)
        && let Some(blocks) = held(base)
    {
        return blocks.dequantize(base.weight().device())?.to_dtype(base.weight().dtype());
    }
    Ok(base.weight().clone())
}

/// The weights a decoder layer's projections are read from, by the names
/// they end with below a layer, as the tensor-parallel split names them.
struct Projections {
    layers: String,
    leaves: Vec<String>,
}

impl Projections {
    /// The projections of `architecture` whose weight the decoder holds as
    /// it was read. A weight it transposes (GPT-2's Conv1D) or cuts out of a
    /// fused tensor (stacked query, key and value; gate and up in one) is a
    /// new tensor the placeholder's identity does not reach, so none of
    /// those families' projections is quantized, and the run says so in its
    /// count of weights held.
    fn of(architecture: &Architecture) -> Self {
        let names = architecture.names;
        let layers = format!("{}.", names.layers);
        // Latent attention multiplies its query's up projection outside the
        // one function every other projection goes through.
        if architecture.conv1d
            || architecture.fused_feed_forward
            || architecture.qkv_layout != QkvLayout::Separate
            || architecture.latent.is_some()
        {
            return Self { layers, leaves: Vec::new() };
        }
        let attention = |leaf: &str| format!("{}.{leaf}", names.attention);
        let mut leaves = vec![
            attention(names.query),
            attention(names.key),
            attention(names.value),
            attention(names.output),
            names.up.to_owned(),
            names.down.to_owned(),
        ];
        leaves.extend(names.gate.map(str::to_owned));
        // Mixtral's experts, `experts.{e}.w1`, `w3` and `w2`.
        if architecture.experts.as_ref().is_some_and(|experts| experts.layout == ExpertLayout::Mixtral) {
            leaves.extend(["w1".to_owned(), "w3".to_owned(), "w2".to_owned()]);
        }
        Self { layers, leaves }
    }

    /// Whether `name` is a decoder projection's weight.
    fn holds(&self, name: &str) -> bool {
        if !name.contains(&self.layers) {
            return false;
        }
        let Some(stem) = name.strip_suffix(".weight") else { return false };
        // A bare suffix (an expert's `w1`) counts only below the experts.
        self.leaves
            .iter()
            .any(|leaf| stem.ends_with(&format!(".{leaf}")) && (leaf.contains('.') || stem.contains(".experts.")))
    }
}

/// The backend: the source's weights, the block format, and how many
/// projections were quantized and kept.
struct Quantizing {
    inner: VarBuilder<'static>,
    format: GgmlDType,
    projections: Projections,
    counts: Arc<(AtomicUsize, AtomicUsize)>,
}

impl Quantizing {
    fn read(&self, name: &str, shape: Option<Shape>, hints: Init, dtype: DType) -> candle_core::Result<Tensor> {
        let stored = match &shape {
            Some(shape) => self.inner.get_with_hints_dtype(shape.clone(), name, hints, dtype)?,
            None => self.inner.get_unchecked_dtype(name, dtype)?,
        };
        if !self.projections.holds(name) || stored.rank() != 2 || !stored.dtype().is_float() {
            return Ok(stored);
        }
        // Blocks run along a row: a row that is not whole blocks stays f32.
        if stored.dim(1)? % self.format.block_size() != 0 {
            self.counts.1.fetch_add(1, Ordering::Relaxed);
            return Ok(stored);
        }
        let host = stored.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let blocks = QTensor::quantize(&host, self.format)?;
        let placeholder = Tensor::zeros(1, stored.dtype(), stored.device())?.broadcast_as(stored.dims())?;
        // fallback: a poisoned lock only says another thread panicked holding it.
        HELD.lock().unwrap_or_else(PoisonError::into_inner).insert(placeholder.id(), Arc::new(blocks));
        QUANTIZED.store(true, Ordering::Release);
        self.counts.0.fetch_add(1, Ordering::Relaxed);
        Ok(placeholder)
    }
}

impl SimpleBackend for Quantizing {
    fn get(&self, shape: Shape, name: &str, hints: Init, dtype: DType, _: &Device) -> candle_core::Result<Tensor> {
        self.read(name, Some(shape), hints, dtype)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, _: &Device) -> candle_core::Result<Tensor> {
        self.read(name, None, Init::Const(f64::default()), dtype)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.inner.contains_tensor(name)
    }
}

/// How many projection weights a quantizing builder quantized, and how many
/// it kept at f32 for a row that is not whole blocks.
#[derive(Clone, Default)]
pub(crate) struct Quantized(Arc<(AtomicUsize, AtomicUsize)>);

impl Quantized {
    pub(crate) fn counts(&self) -> (usize, usize) {
        (self.0.0.load(Ordering::Relaxed), self.0.1.load(Ordering::Relaxed))
    }
}

/// A builder over `inner`'s weights that quantizes every decoder projection
/// weight of `architecture` to `format` as it is read, and what it counted.
pub(crate) fn builder(inner: VarBuilder<'static>, format: GgmlDType, architecture: &Architecture) -> (VarBuilder<'static>, Quantized) {
    let (dtype, device) = (inner.dtype(), inner.device().clone());
    let counted = Quantized::default();
    let backend = Quantizing { inner, format, projections: Projections::of(architecture), counts: Arc::clone(&counted.0) };
    (VarBuilder::from_backend(Box::new(backend), dtype, device), counted)
}

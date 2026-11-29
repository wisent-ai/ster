//! Representation finetuning (`ster tune reft`): a low-rank edit of one
//! layer's states (DiReFT, Wu et al., arXiv 2404.03592, the variant without
//! LoReFT's orthonormal projection) learned so the frozen model writes each
//! example's completion. The edit `h + upᵀ (down · h + bias)` applies at
//! every position of every pass, so training and generation read the same
//! edited states; `up` starts at zero, so the first step sees the model as
//! it is, and `down` is drawn from the seed.
//!
//! The loss is supervised fine-tuning's: next-token cross-entropy over each
//! example's completion, one example a step, in an order the seed shuffles
//! anew every epoch. The model's weights are never touched — the edit's
//! `2 · rank · hidden + rank` numbers are the whole trained set.

use std::collections::BTreeMap;
use std::path::Path;

use candle_core::{DType, IndexOp, Tensor, Var};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, loss};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use dane::ToData;
use wisent_errors::Fallible as Result;

use crate::artifact::Intervention;
use crate::failures::{
    refuse,
    tune::reft::{IMAGES_UNREAD, NOTHING_FITS, RANK_NONE},
};
use crate::model::{Edit, SteeringPlan};
use crate::runtime::Runtime;
use crate::tune::{AdamSettings, ExampleSet};
use crate::workflow::progress;

/// What a representation edit is learned with.
#[derive(Debug, Clone)]
pub struct ReftOptions {
    pub layer: usize,
    pub rank: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub max_sequence: usize,
    pub seed: u64,
    pub adam: AdamSettings,
}

/// What a run of `ster tune reft` did.
#[derive(Debug, Clone, ToData)]
pub struct ReftReport {
    pub model: String,
    pub layer: usize,
    pub rank: usize,
    pub examples: usize,
    pub skipped_long: usize,
    pub steps: usize,
    pub first_loss: Option<f64>,
    pub final_loss: Option<f64>,
    /// The mean completion loss of each epoch, in order.
    pub epoch_losses: Vec<f64>,
}

/// Refuses an edit of no rank, before any weight is read.
pub fn check_reft(options: &ReftOptions) -> Result<()> {
    if options.rank == 0 {
        return Err(refuse(&RANK_NONE, &[("rank", "0")]));
    }
    Ok(())
}

/// The mean next-token cross-entropy of `ids[boundary..]` read from
/// `logits` `[1, n, vocab]`.
fn completion_loss(logits: &Tensor, ids: &[u32], boundary: usize, runtime: &Runtime) -> Result<Tensor> {
    let (_, _, vocab) = logits.dims3()?;
    let completion = &ids[boundary..];
    let window = logits
        .i((.., boundary - 1..boundary - 1 + completion.len(), ..))?
        .reshape((completion.len(), vocab))?
        .to_dtype(DType::F32)?;
    let wanted = Tensor::new(completion, runtime.device())?;
    Ok(loss::cross_entropy(&window, &wanted)?)
}

/// The edit `examples` (read from `path`) teach at `options.layer` of
/// `runtime`'s model, and what the run did.
pub fn reft(runtime: &Runtime, examples: &ExampleSet, path: &Path, options: &ReftOptions) -> Result<(Intervention, ReftReport)> {
    check_reft(options)?;
    crate::runtime::validate_layers(&[options.layer], runtime.layer_count())?;
    let shown = path.display().to_string();
    if let Some((index, example)) = examples.examples.iter().enumerate().find(|(_, example)| !example.images.is_empty()) {
        return Err(refuse(
            &IMAGES_UNREAD,
            &[("path", &shown), ("index", &index.to_string()), ("count", &example.images.len().to_string())],
        ));
    }
    let mut encoded = Vec::with_capacity(examples.examples.len());
    let mut shortest = usize::MAX;
    for example in &examples.examples {
        let (ids, boundary) = runtime.encode_example(example.system.as_deref(), &example.prompt, &example.completion)?;
        shortest = shortest.min(ids.len());
        if ids.len() <= options.max_sequence && boundary > 0 && boundary < ids.len() {
            encoded.push((ids, boundary));
        }
    }
    if encoded.is_empty() {
        return Err(refuse(
            &NOTHING_FITS,
            &[
                ("path", &shown),
                ("count", &examples.examples.len().to_string()),
                ("max", &options.max_sequence.to_string()),
                ("shortest", &shortest.to_string()),
            ],
        ));
    }
    let hidden = runtime.hidden_size();
    let device = runtime.device();
    let mut rng = StdRng::seed_from_u64(options.seed);
    // `down` reads the state into `rank` coordinates at the scale a unit
    // state keeps; `up` starts at zero, so the untrained edit moves nothing.
    let drawn = crate::lora::normal_draw(&mut rng, options.rank * hidden, 1.0 / (hidden as f64).sqrt());
    let down = Var::from_tensor(&Tensor::from_vec(drawn, (options.rank, hidden), device)?)?;
    let up = Var::zeros((options.rank, hidden), DType::F32, device)?;
    let bias = Var::zeros(options.rank, DType::F32, device)?;
    let mut optimizer = AdamW::new(
        vec![down.clone(), up.clone(), bias.clone()],
        ParamsAdamW {
            lr: options.learning_rate,
            beta1: options.adam.beta1,
            beta2: options.adam.beta2,
            eps: options.adam.epsilon,
            weight_decay: options.adam.weight_decay,
        },
    )?;
    let mut order: Vec<usize> = (0..encoded.len()).collect();
    let mut first_loss = None;
    let mut final_loss = None;
    let mut epoch_losses = Vec::with_capacity(options.epochs);
    let mut steps = 0;
    for epoch in 0..options.epochs {
        order.shuffle(&mut rng);
        let mut total = 0.0;
        for &slot in &order {
            let (ids, boundary) = &encoded[slot];
            let edit = Edit { down: down.as_tensor().clone(), up: up.as_tensor().clone(), bias: bias.as_tensor().clone() };
            let plan = SteeringPlan::editing(BTreeMap::from([(options.layer, edit)]), hidden, runtime.dtype())?;
            let logits = runtime.forward_steered_rows(&[ids.as_slice()], &plan)?;
            let loss = completion_loss(&logits, ids, *boundary, runtime)?;
            let value = f64::from(loss.to_scalar::<f32>()?);
            optimizer.backward_step(&loss)?;
            first_loss.get_or_insert(value);
            final_loss = Some(value);
            total += value;
            steps += 1;
        }
        let mean = total / encoded.len() as f64;
        epoch_losses.push(mean);
        progress(format!("epoch {}/{} loss {mean:.4}", epoch + 1, options.epochs));
    }
    let learned = Edit { down: down.as_tensor().clone(), up: up.as_tensor().clone(), bias: bias.as_tensor().clone() };
    let metadata = BTreeMap::from([
        ("epochs".to_owned(), options.epochs.to_string()),
        ("learning_rate".to_owned(), options.learning_rate.to_string()),
        ("seed".to_owned(), options.seed.to_string()),
        ("examples".to_owned(), shown),
    ]);
    let intervention = Intervention::of(&runtime.model_id, options.layer, &learned, metadata)?;
    let report = ReftReport {
        model: runtime.model_id.clone(),
        layer: options.layer,
        rank: options.rank,
        examples: encoded.len(),
        skipped_long: examples.examples.len() - encoded.len(),
        steps,
        first_loss,
        final_loss,
        epoch_losses,
    };
    Ok((intervention, report))
}

//! Sparse autoencoders trained on a model's residual stream, read in the two
//! layouts their releases use, and the two things Ster does with one: take a
//! feature's decoder direction as a steering direction, and encode states
//! into feature activations.
//!
//! SAELens (`cfg.json` beside `sae_weights.safetensors`) and Gemma Scope
//! (`params.npz`) store the same four tensors under the same names:
//! `W_enc [d_in, d_sae]`, `b_enc [d_sae]`, `W_dec [d_sae, d_in]` and
//! `b_dec [d_in]`, with a JumpReLU autoencoder adding `threshold [d_sae]`.
//! A feature's decoder row is the direction the autoencoder writes back into
//! the stream when that feature fires, which is what makes it a steering
//! direction (Templeton et al., "Scaling Monosemanticity", 2024).

use std::path::{Path, PathBuf};

use wisent_errors::Fallible as Result;
use tensory::{DType, Device, Tensor};

use crate::{
    failures::{
        model::download_refusal,
        refuse,
        workflow::sae::{FEATURE_PAST, SAE_SHAPE, SAE_UNREADABLE, SAE_WIDTH},
    },
    runtime::hub::Repo,
};

/// SAELens' configuration file.
const CONFIG: &str = "cfg.json";
/// SAELens' weights file.
const WEIGHTS: &str = "sae_weights.safetensors";
/// Gemma Scope's weights file.
const PARAMS: &str = "params.npz";

/// Which release layout an autoencoder was read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    SaeLens,
    GemmaScope,
}

impl Layout {
    pub fn name(self) -> &'static str {
        match self {
            Self::SaeLens => "saelens",
            Self::GemmaScope => "gemma-scope",
        }
    }
}

/// One sparse autoencoder, its weights in F32 on the CPU.
#[derive(Debug, Clone)]
pub struct Autoencoder {
    /// Where it was read from, as a refusal names it.
    pub source: String,
    pub layout: Layout,
    /// The width of the stream it reads, `d_in`.
    pub width: usize,
    /// How many features it has, `d_sae`.
    pub features: usize,
    /// The hook it was trained on, as SAELens' `cfg.json` names it
    /// (`blocks.12.hook_resid_post`); Gemma Scope's archive names none.
    pub hook: Option<String>,
    /// Whether `b_dec` is subtracted from a state before it is encoded:
    /// SAELens' `apply_b_dec_to_input`, which SAELens reads as true when its
    /// configuration leaves it out; Gemma Scope's encoder never subtracts it.
    pub centers_input: bool,
    encoder: Tensor,
    encoder_bias: Tensor,
    decoder: Tensor,
    decoder_bias: Tensor,
    threshold: Option<Tensor>,
}

impl Autoencoder {
    /// Reads the autoencoder at `source`: a local directory, or a Hugging
    /// Face repository id at `revision`, with `within` the folder inside it
    /// that holds the files (a release of many autoencoders keeps each in
    /// its own). SAELens' layout is looked for first, then Gemma Scope's.
    pub fn read(source: &str, within: Option<&str>, revision: Option<&str>) -> Result<Self> {
        let shown = match within {
            Some(within) => format!("{source}/{within}"),
            None => source.to_owned(),
        };
        let files = if names_a_path(source) || Path::new(source).is_dir() {
            local(source, within)
        } else {
            remote(source, within, revision, &shown)?
        };
        let unreadable = |error: String| refuse(&SAE_UNREADABLE, &[("path", &shown), ("error", &error)]);
        let device = Device::Cpu;
        let (layout, mut tensors, config) = match files {
            Files::SaeLens { config, weights } => {
                let text = std::fs::read_to_string(&config)
                    .map_err(|error| unreadable(format!("{}: {error}", config.display())))?;
                let config: dane::Value = dane::from_str(&text)
                    .map_err(|error| unreadable(format!("{}: {error}", config.display())))?;
                let tensors = tensory::safetensors::load(&weights, &device)
                    .map_err(|error| unreadable(format!("{}: {error}", weights.display())))?
                    .into_iter()
                    .collect::<Vec<_>>();
                (Layout::SaeLens, tensors, Some(config))
            }
            Files::GemmaScope { params } => {
                let tensors = Tensor::read_npz(&params)
                    .map_err(|error| unreadable(format!("{}: {error}", params.display())))?;
                (Layout::GemmaScope, tensors, None)
            }
            Files::Neither { error } => return Err(unreadable(error)),
        };
        let mut take = |name: &str| -> Result<Option<Tensor>> {
            match tensors.iter().position(|(held, _)| held == name) {
                Some(index) => {
                    let (_, tensor) = tensors.swap_remove(index);
                    tensor
                        .to_dtype(DType::F32)
                        .map(Some)
                        .map_err(|error| unreadable(format!("{name}: {error}")))
                }
                None => Ok(None),
            }
        };
        let mut required = |name: &str| -> Result<Tensor> {
            take(name)?.ok_or_else(|| unreadable(format!("it holds no {name}")))
        };
        let encoder = required("W_enc")?;
        let decoder = required("W_dec")?;
        let encoder_bias = required("b_enc")?;
        let decoder_bias = required("b_dec")?;
        let threshold = take("threshold")?;
        let (width, features) = match encoder.dims() {
            [width, features] => (*width, *features),
            dims => {
                return Err(refuse(
                    &SAE_SHAPE,
                    &[
                        ("path", &shown),
                        ("tensor", "W_enc"),
                        ("found", &format!("{dims:?}")),
                        ("features", "d_sae"),
                        ("width", "d_in"),
                        ("expected", "[d_in, d_sae]"),
                    ],
                ));
            }
        };
        let expect = |tensor: &str, held: &Tensor, expected: &[usize]| -> Result<()> {
            if held.dims() == expected {
                return Ok(());
            }
            Err(refuse(
                &SAE_SHAPE,
                &[
                    ("path", &shown),
                    ("tensor", tensor),
                    ("found", &format!("{:?}", held.dims())),
                    ("features", &features.to_string()),
                    ("width", &width.to_string()),
                    ("expected", &format!("{expected:?}")),
                ],
            ))
        };
        expect("W_dec", &decoder, &[features, width])?;
        expect("b_enc", &encoder_bias, &[features])?;
        expect("b_dec", &decoder_bias, &[width])?;
        if let Some(threshold) = &threshold {
            expect("threshold", threshold, &[features])?;
        }
        let hook = config
            .as_ref()
            .and_then(|config| config.get("hook_name"))
            .and_then(dane::Value::as_str)
            .map(str::to_owned);
        let centers_input = match &config {
            // fallback: SAELens' own default for apply_b_dec_to_input is true.
            Some(config) => config
                .get("apply_b_dec_to_input")
                .and_then(dane::Value::as_bool)
                // fallback: a config not stating whether it applies b_dec to the input applies it, as SAELens defaults
                .unwrap_or(true),
            None => false,
        };
        Ok(Self {
            source: shown,
            layout,
            width,
            features,
            hook,
            centers_input,
            encoder,
            encoder_bias,
            decoder,
            decoder_bias,
            threshold,
        })
    }

    /// Refuses a model whose residual stream is not this autoencoder's width.
    pub fn check_width(&self, model: &str, layer: usize, hidden: usize) -> Result<()> {
        if self.width == hidden {
            return Ok(());
        }
        Err(refuse(
            &SAE_WIDTH,
            &[
                ("model", model),
                ("layer", &layer.to_string()),
                ("path", &self.source),
                ("width", &self.width.to_string()),
                ("hidden", &hidden.to_string()),
            ],
        ))
    }

    /// Feature `feature`'s decoder row, the direction it writes into the
    /// stream, and that row's length.
    pub fn direction(&self, feature: usize) -> Result<(Vec<f32>, f32)> {
        if feature >= self.features {
            return Err(refuse(
                &FEATURE_PAST,
                &[
                    ("feature", &feature.to_string()),
                    ("path", &self.source),
                    ("last", &(self.features - 1).to_string()),
                    ("features", &self.features.to_string()),
                ],
            ));
        }
        let row = self
            .decoder
            .get(feature)
            .and_then(|row| row.to_vec1::<f32>())
            .map_err(|error| refuse(&SAE_UNREADABLE, &[("path", &self.source), ("error", &format!("W_dec row {feature}: {error}"))]))?;
        let length = row.iter().map(|value| value * value).sum::<f32>().sqrt();
        Ok((row, length))
    }

    /// The feature activations of `states`, each a `d_in`-long read: ReLU
    /// of `(x - b_dec) W_enc + b_enc` (without the subtraction when the
    /// autoencoder does not center its input), and for a JumpReLU
    /// autoencoder every pre-activation at or below its feature's threshold
    /// set to zero instead.
    pub fn encode(&self, states: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let fail = |error: tensory::Error| {
            refuse(&SAE_UNREADABLE, &[("path", &self.source), ("error", &format!("encoding: {error}"))])
        };
        let flat: Vec<f32> = states.iter().flatten().copied().collect();
        let x = Tensor::from_vec(flat, (states.len(), self.width), &Device::Cpu).map_err(fail)?;
        let x = match self.centers_input {
            true => x.broadcast_sub(&self.decoder_bias).map_err(fail)?,
            false => x,
        };
        let pre = x
            .matmul(&self.encoder)
            .and_then(|pre| pre.broadcast_add(&self.encoder_bias))
            .map_err(fail)?;
        let activations = match &self.threshold {
            Some(threshold) => pre
                .broadcast_gt(threshold)
                .and_then(|open| open.to_dtype(DType::F32))
                .and_then(|open| pre.mul(&open))
                .map_err(fail)?,
            None => pre.relu().map_err(fail)?,
        };
        activations.to_vec2::<f32>().map_err(fail)
    }
}

mod files;
use files::{Files, local, names_a_path, remote};

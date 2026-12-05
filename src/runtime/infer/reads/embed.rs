//! A text's embedding: the mean over its positions of one pass's states —
//! after the final norm, or after one decoder layer — scaled to unit
//! length, as `ster serve` answers `/v1/embeddings`.

use wisent_errors::Fallible as Result;
use tensory::{DType, Tensor};

use crate::failures::{model::decoder::POSITIONS_UNKEPT, refuse};

use super::super::{Runtime, validate_layers};

impl Runtime {
    /// The unit-length mean of `tokens`' states: the residual stream after
    /// the final norm, or after `layer` when one is named. A mean of no
    /// length, which has no direction, is answered as it is.
    pub fn embedding(&self, tokens: &[u32], layer: Option<usize>) -> Result<Vec<f32>> {
        if let Some(layer) = layer {
            validate_layers(&[layer], self.layer_count())?;
        }
        let model = self.model.causal(concat!(crate::own_program!(), " serve's /v1/embeddings"))?;
        let input = Tensor::new(tokens, &self.device)?.unsqueeze(0)?;
        let mut cache = self.cache(model, false)?;
        let captured: Vec<usize> = layer.into_iter().collect();
        let output = model.forward(&input, 0, &mut cache, None, &captured)?;
        let states = match layer {
            Some(layer) => {
                let kept = output.positions.get(&layer);
                // fallback: a layer not kept has no rows
                let rows = kept.map_or(Ok(0), |states| states.dim(0))?;
                let Some(states) = kept.filter(|_| rows == tokens.len()) else {
                    return Err(refuse(
                        &POSITIONS_UNKEPT,
                        &[
                            ("layer", &layer.to_string()),
                            ("kept", &rows.to_string()),
                            ("tokens", &tokens.len().to_string()),
                        ],
                    ));
                };
                states.clone()
            }
            None => output.hidden.squeeze(0)?,
        };
        let mean = states.to_dtype(DType::F32)?.mean(0)?.to_vec1::<f32>()?;
        let length = mean.iter().map(|value| f64::from(*value).powi(2)).sum::<f64>().sqrt();
        if length > 0.0 {
            return Ok(mean.into_iter().map(|value| (f64::from(value) / length) as f32).collect());
        }
        Ok(mean)
    }
}

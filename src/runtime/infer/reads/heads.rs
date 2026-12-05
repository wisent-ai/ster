//! One text read with every attention head's output kept at the layers
//! asked for: the read `ster vector iti` probes heads on.

use std::collections::BTreeMap;

use wisent_errors::Fallible as Result;
use tensory::Tensor;

use crate::failures::{refuse, workflow::iti::HEADS_ABSENT};

use super::super::{Runtime, validate_layers};

/// One layer's heads as a read kept them: the last position's output of
/// every head before the output projection, `heads` rows of `width`
/// values, and that projection's weight, `hidden` rows of `heads · width`
/// values, which maps a head's output into the residual stream.
#[derive(Debug, Clone)]
pub struct LayerHeads {
    pub heads: usize,
    pub width: usize,
    pub outputs: Vec<Vec<f32>>,
    pub projection: Tensor,
}

impl Runtime {
    /// `text`, read as a prompt is read, with every head's output kept at
    /// `layers`; refused for a layer whose mixer has no attention heads (a
    /// state-space or convolution layer, or a model of no attention).
    pub fn head_outputs(&self, text: &str, layers: &[usize]) -> Result<BTreeMap<usize, LayerHeads>> {
        validate_layers(layers, self.layer_count())?;
        let model = self.model.causal(concat!(crate::own_program!(), " vector iti"))?;
        let ids = self.encode_prompt(text)?;
        let input = Tensor::new(ids.as_slice(), &self.device)?.unsqueeze(0)?;
        let mut cache = self.cache(model, false)?;
        cache.capture_heads(layers);
        model.forward(&input, 0, &mut cache, None, &[])?;
        // fallback: a forward pass that kept no heads read none
        let mut kept = cache.take_heads().map(|capture| capture.outputs).unwrap_or_default();
        layers
            .iter()
            .map(|&layer| {
                let Some((outputs, projection)) = kept.remove(&layer) else {
                    return Err(refuse(
                        &HEADS_ABSENT,
                        &[("layer", &layer.to_string()), ("model", &self.model_id)],
                    ));
                };
                let (heads, width) = outputs.dims2()?;
                Ok((
                    layer,
                    LayerHeads {
                        heads,
                        width,
                        outputs: outputs.to_vec2::<f32>()?,
                        projection,
                    },
                ))
            })
            .collect()
    }
}

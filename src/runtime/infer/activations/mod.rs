//! The hidden states a prompt produces at the layers asked: its last
//! position's, steered or not, and the mean over its positions from one on.

use super::*;

impl Runtime {
    /// The hidden states one prompt produces at the requested layers.
    ///
    /// This is the read behind `train`, `optimize`, `evaluate` and `extract`,
    /// and it encodes through [`Runtime::encode_prompt`] for a reason that is
    /// not symmetry. A direction is a displacement between two points in the
    /// residual stream, and where those points sit depends on the markers
    /// around the text that produced them: under a template the model is
    /// answering a user turn, without one it is continuing a document. Fitting
    /// a direction from raw pair text and then adding it during a templated
    /// decode measures one space and steers another.
    pub fn activations(&self, prompt: &str, layers: &[usize]) -> Result<Vec<(usize, Vec<f32>)>> {
        self.activations_steered(prompt, layers, None)
    }

    /// [`Runtime::activations`] read while `steering` is added to the
    /// residual stream, so a caller can see where a steered run's states
    /// land beside the unsteered ones. `None` is the unsteered read itself.
    pub fn activations_steered(
        &self,
        prompt: &str,
        layers: &[usize],
        steering: Option<&SteeringPlan>,
    ) -> Result<Vec<(usize, Vec<f32>)>> {
        validate_layers(layers, self.layer_count())?;
        let ids = self.encode_prompt(prompt)?;
        let model = match &self.model {
            Network::Causal(model) => model,
            Network::EncoderDecoder(model) => {
                return self.activations_encoder_decoder(model, &ids, layers, steering);
            }
        };
        let input = Tensor::new(ids.as_slice(), &self.device)?.unsqueeze(0)?;
        let mut cache = self.cache(model, false)?;
        let output = model.forward(&input, 0, &mut cache, steering, layers)?;
        requested_activations(output.activations, layers)
    }

    /// The mean, at each of `layers`, of the states of `ids` from position
    /// `from` on, each taken after its layer as [`Runtime::activations`]
    /// takes the last one: the read `--position mean` (from the first
    /// token) and `answer-mean` (from the answer's first token) fit on.
    pub fn mean_activations(&self, ids: &[u32], layers: &[usize], from: usize) -> Result<Vec<(usize, Vec<f32>)>> {
        validate_layers(layers, self.layer_count())?;
        let model = self.model.causal(concat!(crate::own_program!(), " vector --position mean and answer-mean"))?;
        let input = Tensor::new(ids, &self.device)?.unsqueeze(0)?;
        let mut cache = self.cache(model, false)?;
        let output = model.forward(&input, 0, &mut cache, None, layers)?;
        layers
            .iter()
            .map(|&layer| {
                let kept = output.positions.get(&layer);
                // fallback: a layer not kept has no rows
                let rows = kept.map_or(Ok(0), |states| states.dim(0))?;
                let Some(states) = kept.filter(|_| rows == ids.len() && from < rows) else {
                    return Err(crate::failures::refuse(
                        &crate::failures::model::decoder::POSITIONS_UNKEPT,
                        &[
                            ("layer", &layer.to_string()),
                            ("kept", &rows.to_string()),
                            ("tokens", &ids.len().to_string()),
                        ],
                    ));
                };
                let mean = states
                    .narrow(0, from, rows - from)?
                    .to_dtype(tensory::DType::F32)?
                    .mean(0)?
                    .to_vec1::<f32>()?;
                Ok((layer, mean))
            })
            .collect()
    }
}

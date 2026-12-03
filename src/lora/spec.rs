//! The shape an operator asks of a run's adapters: their rank and scale,
//! the projections and layers that carry them, and the variant they are.

use super::*;

#[derive(Debug, Clone)]
pub struct Spec {
    pub rank: usize,
    pub alpha: f64,
    pub targets: Vec<Target>,
    pub layers: Vec<usize>,
    /// Seeds the draw that fills `A`. Two runs of the same command must produce
    /// the same adapter, and Candle's initialiser draws from the device's own
    /// generator, so the seed has to reach the device before the first tensor
    /// is created rather than only shuffling the example order later.
    pub seed: u64,
    /// The image path `--train-vision` adapts as well, on a vision-language
    /// checkpoint; `None` trains the decoder's adapters alone.
    pub vision: Option<VisionTraining>,
    /// Whether the update is scaled by `alpha / sqrt(rank)` (rank-stabilized
    /// LoRA, Kalajdzievski, arXiv 2312.03732) rather than `alpha / rank`,
    /// which keeps a high rank from shrinking the update to nothing.
    pub rank_stabilized: bool,
    /// Whether each adapter is weight-decomposed (DoRA, Liu et al., arXiv
    /// 2402.09353): a trained per-output magnitude beside the low-rank
    /// direction update.
    pub decomposed: bool,
}

impl Spec {
    /// Checks everything a spec can get wrong before a model is touched.
    ///
    /// An empty `layers` list is deliberately valid and means "every layer":
    /// the CLI parses `--layers all` before it knows how many layers the model
    /// has, so it hands the emptiness down and [`Spec::resolved`] expands it
    /// once the count is known. An empty `targets` list has no such excuse.
    pub fn check(&self) -> Result<()> {
        if self.rank == 0 {
            return Err(refuse(&RANK_ZERO, &[("rank", &self.rank.to_string())]));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(refuse(&ALPHA_UNUSABLE, &[("alpha", &self.alpha.to_string())]));
        }
        let named: Vec<&str> = self.targets.iter().map(|target| target.name()).collect();
        if self.targets.is_empty() {
            return Err(refuse(&TARGETS_NONE, &[("targets", "\"\"")]));
        }
        for (index, target) in self.targets.iter().enumerate() {
            if self.targets[..index].contains(target) {
                return Err(refuse(
                    &TARGET_TWICE,
                    &[("target", target.name()), ("targets", &named.join(","))],
                ));
            }
        }
        // A shared expert adapter's magnitude would have to be each expert's
        // own row norms at once.
        if self.decomposed
            && let Some(target) = self.targets.iter().find(|target| target.is_expert())
        {
            return Err(refuse(&EXPERT_DECOMPOSED, &[("target", target.name()), ("targets", &named.join(","))]));
        }
        Ok(())
    }

    /// [`Self::check`], a model with at least one layer, and every layer the
    /// spec names within the model's `layer_count`.
    pub fn validate(&self, layer_count: usize) -> Result<()> {
        self.check()?;
        if layer_count == 0 {
            return Err(refuse(&LAYERS_NONE, &[("count", "0")]));
        }
        if let Some(layer) = self.layers.iter().find(|layer| **layer >= layer_count) {
            let listed: Vec<String> = self.layers.iter().map(usize::to_string).collect();
            return Err(refuse(
                &LAYER_PAST,
                &[
                    ("layer", &layer.to_string()),
                    ("count", &layer_count.to_string()),
                    ("last", &layer_count.saturating_sub(1).to_string()),
                    ("layers", &listed.join(",")),
                ],
            ));
        }
        Ok(())
    }

    /// The spec with `layers` pinned to concrete indices.
    ///
    /// Callers that hold the layer count run this once and pass the result
    /// everywhere, so the adapters that get built and the layer list recorded in
    /// the artifact can never disagree. Sorting and de-duplicating also fixes the
    /// order in which random factors are drawn, which is what makes `--seed`
    /// mean something.
    pub fn resolved(&self, layer_count: usize) -> Self {
        let mut layers = if self.layers.is_empty() {
            (0..layer_count).collect::<Vec<_>>()
        } else {
            self.layers.clone()
        };
        layers.sort_unstable();
        layers.dedup();
        Self {
            rank: self.rank,
            alpha: self.alpha,
            targets: self.targets.clone(),
            layers,
            seed: self.seed,
            vision: self.vision,
            rank_stabilized: self.rank_stabilized,
            decomposed: self.decomposed,
        }
    }

    /// The constant the low-rank product is multiplied by: `alpha / rank`,
    /// or `alpha / sqrt(rank)` for rank-stabilized adapters.
    ///
    /// Dividing by the rank is what lets an operator raise the rank without also
    /// raising the effective learning rate of the update; the square root is
    /// what keeps that division from starving a high rank of any update.
    pub fn scale(&self) -> f64 {
        scale(self.alpha, self.rank, self.rank_stabilized)
    }

    /// States the LoRA variant in a resume fingerprint: only a variant that is
    /// on is written, so a plain run's fingerprint, and the checkpoints it
    /// resumes, are what they were before variants existed.
    pub fn note_variant(&self, fingerprint: &mut std::collections::BTreeMap<String, dane::Value>) {
        if self.rank_stabilized {
            fingerprint.insert("rank_stabilized".to_owned(), dane::Value::from(true));
        }
        if self.decomposed {
            fingerprint.insert("dora".to_owned(), dane::Value::from(true));
        }
    }
}

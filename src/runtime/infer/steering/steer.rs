//! The plan that adds steering artifacts to a loaded model's residual
//! stream, and the checks every artifact passes before it touches the model.

use wisent_errors::Fallible as Result;

use crate::{
    artifact::SteeringArtifact,
    failures::{
        refuse,
        runtime::steer::{MODEL_OTHER, WIDTH_OTHER},
    },
    model::SteeringPlan,
};

use super::super::{Runtime, validate_layers};

impl Runtime {
    /// The plan that adds `artifact`'s vectors, scaled by `strength`, to this
    /// model's residual stream — refused when the artifact was fitted on
    /// another model, at another width, or names a layer this model lacks.
    ///
    /// Strength selection and projection steer with one artifact, so both
    /// read it through these checks rather than each keeping its own copy.
    pub fn steering_plan(
        &self,
        artifact: &SteeringArtifact,
        strength: f64,
    ) -> Result<SteeringPlan> {
        self.check_steering(artifact)?;
        SteeringPlan::new(
            artifact
                .vectors
                .iter()
                .map(|vector| (vector.layer, vector.values.clone())),
            strength,
            self.hidden_size(),
            &self.device,
            self.dtype,
        )
    }

    /// One plan adding every artifact in `parts` at its own strength: at each
    /// layer the sum of every part's vector times its strength
    /// ([`Runtime::steering_plan_composed`] with nothing ablated, on every
    /// pass). `None` for no parts; refused when every strength is zero or one
    /// is not finite, since such a mix steers nothing or nothing sensible.
    pub fn steering_plan_mixed(
        &self,
        parts: &[(&SteeringArtifact, f64)],
    ) -> Result<Option<SteeringPlan>> {
        self.steering_plan_composed(&super::compose::Steering::added(parts))
    }

    /// The checks every steering artifact passes before it touches this
    /// model: a valid document, fitted for this model, at this width, at
    /// layers this model has.
    pub fn check_steering(&self, artifact: &SteeringArtifact) -> Result<()> {
        artifact.validate()?;
        let model = self.model_id.as_str();
        let trait_name = artifact.trait_name.as_str();
        if artifact.model != model {
            return Err(refuse(
                &MODEL_OTHER,
                &[
                    ("model", model),
                    ("trait_name", trait_name),
                    ("trained", &format!("{:?}", artifact.model)),
                ],
            ));
        }
        if artifact.hidden_size != self.hidden_size() {
            return Err(refuse(
                &WIDTH_OTHER,
                &[
                    ("model", model),
                    ("trait_name", trait_name),
                    ("trained", &artifact.hidden_size.to_string()),
                    ("width", &self.hidden_size().to_string()),
                ],
            ));
        }
        validate_layers(
            &artifact
                .vectors
                .iter()
                .map(|vector| vector.layer)
                .collect::<Vec<_>>(),
            self.layer_count(),
        )
    }
}

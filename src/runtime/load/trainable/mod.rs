//! A model loaded with fresh trainable adapters, the base weights mapped
//! read-only and only the adapters registered in the run's variable map.

use super::*;

impl Runtime {
    /// Loads a model with fresh trainable adapters; the `VarMap` owns them.
    ///
    /// The base weights are mapped read-only exactly as `load` maps them and
    /// are never registered in the returned map, which is what makes "train
    /// only the adapters" a structural property rather than a convention: the
    /// optimizer is handed `varmap.all_vars()` and there is nothing else in it.
    pub fn load_trainable(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        spec: &lora::Spec,
    ) -> Result<(Self, VarMap)> {
        Self::load_trainable_at(model, revision, device, spec, Precision::F32)
    }

    /// The same load at a stated precision, and the one place the two dtypes
    /// differ.
    ///
    /// The base weights are mapped at `precision`; the adapters are created at
    /// `param_dtype`, which is always F32. That split is the whole of mixed
    /// precision and it is not decoration: a low-rank update is small relative
    /// to the weight it corrects, and in half precision an update below the
    /// weight's own ulp rounds to nothing — the adapter would train and the
    /// model would not move. `AdamW` builds both moments at each variable's
    /// own dtype, so keeping the variables in F32 keeps the optimizer state
    /// F32 for free, and `lora::Adapter::forward` already casts each factor to
    /// the activation's dtype through a differentiable `to_dtype`, whose
    /// backward casts the gradient back. Nothing between the two dtypes has to
    /// be arranged; it only has to not be undone.
    pub fn load_trainable_at(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        spec: &lora::Spec,
        precision: Precision,
    ) -> Result<(Self, VarMap)> {
        let base = BaseLoad::resolve(model, revision, device, precision)?;
        spec.validate(base.config.num_hidden_layers)?;
        base.architecture
            .check_targets(&spec.targets, &base.config, model)?;
        let spec = spec.resolved(base.config.num_hidden_layers);
        let widths = lora::Widths::for_decoder(&base.config, &base.architecture);
        let sites = lora::vision_sites(spec.vision, base.vision.as_ref().map(|(vision, _)| vision), model)?;
        let varmap = VarMap::new();
        let adapters =
            lora::Adapters::fresh(&spec, &varmap, widths, &sites, &base.device, base.param_dtype)?;
        let model_impl = base.decoder(model, adapters)?;
        Ok((base.finish(model, model_impl)?, varmap))
    }
}

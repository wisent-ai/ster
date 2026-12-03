//! Fresh trainable adapters: every factor drawn from one seeded generator
//! and registered in the run's variable map.

use super::*;

impl Adapters {
    /// Fresh trainable adapters registered in `varmap`; A is normal(0, 1/rank), B is zeros.
    ///
    /// Zeroing `b` means the update starts at exactly zero, so the first training
    /// step sees the base model's own behaviour rather than noise injected into
    /// every projection. Registering through [`VarMap::get`] is what makes
    /// `VarMap::all_vars` return the trainable set and nothing else: the base
    /// weights arrive from a mmap'd `VarBuilder` and are never registered.
    /// The decoder's adapters are drawn first and the vision `sites`' after
    /// them, from the one seeded generator, so a run without vision adapters
    /// draws exactly what it drew before they existed.
    pub fn fresh(
        spec: &Spec,
        varmap: &VarMap,
        widths: Widths,
        sites: &[VisionSite],
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        // Its one caller, `Runtime::load_trainable_at`, runs
        // `spec.validate(base.config.num_hidden_layers)?`, which refuses
        // `self.targets.is_empty()` and `layer_count == 0`, then hands it
        // `spec.resolved(..)`, whose empty `layers` became `0..layer_count`.
        assert!(
            !spec.layers.is_empty() && !spec.targets.is_empty(),
            "a resolved, validated spec names layers and targets"
        );
        // Candle's initialisers draw from the device's generator, and the CPU
        // device refuses `set_seed` outright, so a run could not reproduce its
        // own adapter. The draw is done here instead, from an RNG this crate
        // seeds, and written into the registered variable — same tensors, same
        // `VarMap`, but the same command now yields the same adapter on every
        // device.
        let mut draw = Draw {
            rng: StdRng::seed_from_u64(spec.seed),
            varmap,
            rank: spec.rank,
            scale: spec.scale(),
            decomposed: spec.decomposed,
            device,
            dtype,
        };
        let mut layers = spec.layers.clone();
        layers.sort_unstable();
        layers.dedup();
        let mut entries = BTreeMap::new();
        for layer in layers {
            for target in &spec.targets {
                let (outputs, inputs) = target.widths(widths);
                let names = Adapter::tensor_names(layer, *target);
                let magnitude = Adapter::magnitude_name(layer, *target);
                entries.insert((layer, *target), draw.adapter(names, magnitude, outputs, inputs)?);
            }
        }
        let mut vision = BTreeMap::new();
        for site in sites {
            let names = VisionSite::tensor_names(&site.module);
            let magnitude = VisionSite::magnitude_name(&site.module);
            vision.insert(site.module.clone(), draw.adapter(names, magnitude, site.outputs, site.inputs)?);
        }
        Ok(Self { entries, vision })
    }
}

/// One run's draw of fresh factors: the seeded generator every factor `a`
/// is filled from in turn, and where and how the pairs are registered.
struct Draw<'a> {
    rng: StdRng,
    varmap: &'a VarMap,
    rank: usize,
    scale: f64,
    /// Whether each pair also gets a DoRA magnitude vector.
    decomposed: bool,
    device: &'a Device,
    dtype: DType,
}

impl Draw<'_> {
    /// A fresh pair under `(a_name, b_name)` for a projection of `outputs ×
    /// inputs`: `a` drawn, `b` zero, and on a decomposed run a magnitude
    /// under `magnitude_name`, zero until the first pass seeds it.
    fn adapter(
        &mut self,
        (a_name, b_name): (String, String),
        magnitude_name: String,
        outputs: usize,
        inputs: usize,
    ) -> Result<Adapter> {
        let (rank, device, dtype) = (self.rank, self.device, self.dtype);
        let a = self
            .varmap
            .get((rank, inputs), &a_name, Init::Const(0.0), dtype, device)
            .map_err(|error| unallocatable(&a_name, &[rank, inputs], error))?;
        let draw = normal_draw(&mut self.rng, rank * inputs, 1.0 / rank as f64);
        Tensor::from_vec(draw, (rank, inputs), device)
            .and_then(|tensor| tensor.to_dtype(dtype))
            .and_then(|seeded| {
                // `varmap.get((rank, inputs), &a_name, ...)` above answered
                // `Ok`, and Candle's `VarMap::get` answers only a variable it
                // holds under that name, inserting one it creates
                // (`tensor_data.insert(path.to_string(), var)`).
                self.varmap
                    .data()
                    .lock()
                    // fallback: a poisoned lock only says another thread panicked holding it.
                    .unwrap_or_else(PoisonError::into_inner)
                    .get(&a_name)
                    .expect("VarMap::get registered the tensor it returned")
                    .set(&seeded)
            })
            .map_err(|error| unallocatable(&a_name, &[rank, inputs], error))?;
        let b = self
            .varmap
            .get((outputs, rank), &b_name, Init::Const(0.0), dtype, device)
            .map_err(|error| unallocatable(&b_name, &[outputs, rank], error))?;
        let magnitude = if self.decomposed {
            let vector = self
                .varmap
                .get(outputs, &magnitude_name, Init::Const(0.0), dtype, device)
                .map_err(|error| unallocatable(&magnitude_name, &[outputs], error))?;
            // As for `a` above: `VarMap::get` answered `Ok`, so it holds the
            // variable under this name.
            let variable = self
                .varmap
                .data()
                .lock()
                // fallback: a poisoned lock only says another thread panicked holding it.
                .unwrap_or_else(PoisonError::into_inner)
                .get(&magnitude_name)
                .expect("VarMap::get registered the tensor it returned")
                .clone();
            Some(Magnitude { vector, variable: Some(variable), seeded: Arc::new(AtomicBool::new(false)) })
        } else {
            None
        };
        Ok(Adapter { a, b, scale: self.scale, magnitude })
    }
}

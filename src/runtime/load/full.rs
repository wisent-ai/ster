//! Loading a model whose base weights a run trains (`ster tune --full`), and
//! a frozen copy of them to measure a policy against, each split and
//! sharded across the run's ranks as its `World` says.

use wisent_errors::Fallible as Result;
use candle_nn::VarMap;

use super::super::{DeviceChoice, Runtime, device::Precision};
use super::BaseLoad;
use crate::{distributed::World, lora};

impl Runtime {
    /// Loads a model whose every base weight is a trained variable, in F32,
    /// with no adapter; the `VarMap` owns the weights.
    ///
    /// Each weight the decoder reads is read as `load` reads it and then
    /// registered in the map under the name the decoder asked for, and the
    /// decoder holds the variable itself, so a step that sets a variable
    /// changes what the next forward pass computes with. A decoder that
    /// computes a tensor of its own from a weight when it is built would
    /// hold a copy no step reaches; `distributed::probe_full` refuses one.
    /// F32 because these are the weights AdamW steps: a step below a
    /// half-precision weight's ulp would round away.
    ///
    /// `world` says how the run splits its projections across
    /// tensor-parallel ranks and shards them across data-parallel ones
    /// (src/distributed/parallel): this rank's decoder is built from its
    /// own slice's head counts and widths, holds only what this rank
    /// stores, and is checked to read every split weight through its hook.
    pub fn load_full(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        world: &World,
    ) -> Result<(Self, VarMap)> {
        let varmap = VarMap::new();
        let runtime = Self::load_split(model, revision, device, world, Some(&varmap))?;
        Ok((runtime, varmap))
    }

    /// A frozen copy of `model`'s base weights, in F32, split and sharded
    /// across `world`'s ranks as [`Runtime::load_full`] splits a trained
    /// one: the reference a full-parameter run measures its KL against.
    pub fn load_frozen(model: &str, revision: Option<&str>, device: DeviceChoice, world: &World) -> Result<Self> {
        Self::load_split(model, revision, device, world, None)
    }

    /// [`Runtime::load_full`] with its weights registered in `varmap`, or
    /// held frozen when it is `None`.
    fn load_split(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        world: &World,
        varmap: Option<&VarMap>,
    ) -> Result<Self> {
        let mut base = BaseLoad::resolve(model, revision, device, Precision::F32)?;
        let (config, architecture) =
            crate::distributed::split_reading(model, world, &base.config, &base.architecture)?;
        let (builder, registered) =
            crate::distributed::parallel_builder(base.builder()?, varmap, world, &architecture);
        let model_impl = crate::model::SteeringLlama::load_with_adapters(
            builder,
            config.clone(),
            architecture.clone(),
            lora::Adapters::default(),
        )
        .map_err(|error| crate::failures::model::weights_unfit(model, error))?;
        base.config = config;
        base.architecture = architecture;
        let mut runtime = base.finish(model, model_impl)?;
        runtime.trains_base = varmap.is_some();
        // No rank fetches another's shard before every rank has registered
        // its shards of this load.
        if world.shards_parameters() {
            world.barrier(crate::distributed::Group::World, "waiting for every rank's shards of the loaded weights")?;
        }
        crate::distributed::probe_parallel(&runtime, &registered)?;
        Ok(runtime)
    }
}

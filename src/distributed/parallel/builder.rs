//! The builder a full-parameter run's decoder reads its weights through: it
//! hands out every floating-point weight as a variable registered in the
//! run's `VarMap` (or, for a frozen reference, as a plain tensor), cut to
//! this rank's tensor-parallel slice, and with `--shard-parameters` keeps
//! only this rank's shard of a projection and hands out a placeholder of
//! the projection's shape the hook knows it by.
//!
//! A weight read twice, as a tied head reads the embedding, is one tensor.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use candle_core::{DType, Device, Shape, Tensor, Var};
use candle_nn::{Init, VarBuilder, VarMap, var_builder::SimpleBackend};

use super::super::ring::equal_counts;
use super::super::{Group, World};
use super::hook::{Hook, Registered, register};
use super::{Cut, Piece, ShardOf};
use crate::model::{Architecture, ExpertLayout};

/// Which projections of a decoder are split, by the names their weights
/// end with below a layer.
struct Sites {
    layers: String,
    column: Vec<String>,
    row: Vec<String>,
}

impl Sites {
    fn of(architecture: &Architecture) -> Self {
        let names = architecture.names;
        let attention = |leaf: &str| format!("{}.{leaf}", names.attention);
        let mut column = vec![attention(names.query), attention(names.key), attention(names.value), names.up.to_owned()];
        column.extend(names.gate.map(str::to_owned));
        let mut row = vec![attention(names.output), names.down.to_owned()];
        // Mixtral's experts, `experts.{e}.w1`, `w3` and `w2`.
        if architecture.experts.as_ref().is_some_and(|experts| experts.layout == ExpertLayout::Mixtral) {
            column.extend(["w1".to_owned(), "w3".to_owned()]);
            row.push("w2".to_owned());
        }
        Self { layers: format!("{}.", names.layers), column, row }
    }

    /// The dimension `name`'s tensor is split along, and whether it is a
    /// weight rather than a bias: dimension 0 for a column-parallel weight
    /// or bias, 1 for a row-parallel weight; `None` for a tensor every
    /// tensor-parallel rank holds whole, a row-parallel bias among them.
    fn site(&self, name: &str) -> Option<(usize, bool)> {
        if !name.contains(&self.layers) {
            return None;
        }
        let (stem, leaf) = name.rsplit_once('.')?;
        let weight = leaf == "weight";
        // A bare suffix (an expert's `w1`) counts only below the experts.
        let ends = |suffix: &String| {
            stem.ends_with(&format!(".{suffix}")) && (suffix.contains('.') || stem.contains(".experts."))
        };
        if self.column.iter().any(ends) && (weight || leaf == "bias") {
            return Some((usize::default(), weight));
        }
        if weight && self.row.iter().any(ends) {
            return Some((1, weight));
        }
        None
    }
}

/// The backend: the source's weights, where trained tensors go, and how
/// this rank splits and shards them.
struct Parallel {
    inner: VarBuilder<'static>,
    varmap: Option<VarMap>,
    world: World,
    sites: Sites,
    registered: Registered,
    held: Mutex<HashMap<String, Tensor>>,
}

impl Parallel {
    /// The tensor already handed out as `name`, viewed as `shape`.
    fn known(&self, name: &str, shape: Option<&Shape>) -> candle_core::Result<Option<Tensor>> {
        // fallback: a poisoned lock only says another thread panicked holding it.
        let held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(tensor) = held.get(name) else {
            return Ok(None);
        };
        match shape {
            Some(shape) if shape != tensor.shape() => tensor.reshape(shape).map(Some),
            _ => Ok(Some(tensor.clone())),
        }
    }

    /// `tensor` as this run keeps it: a variable in the map, or a plain
    /// tensor of its own storage for a frozen copy.
    fn keep(&self, name: &str, tensor: &Tensor) -> candle_core::Result<Tensor> {
        match &self.varmap {
            Some(varmap) => {
                let var = Var::from_tensor(tensor)?;
                let kept = var.as_tensor().clone();
                // fallback: a poisoned lock only says another thread panicked holding it.
                varmap.data().lock().unwrap_or_else(PoisonError::into_inner).insert(name.to_owned(), var);
                Ok(kept)
            }
            None => tensor.force_contiguous(),
        }
    }

    /// The tensor `name` hands out, read from the source and checked to be
    /// `shape` when one is asked for.
    fn read(&self, name: &str, shape: Option<Shape>, hints: Init, dtype: DType) -> candle_core::Result<Tensor> {
        if let Some(known) = self.known(name, shape.as_ref())? {
            return Ok(known);
        }
        let site = self.sites.site(name);
        let tensor_parts = self.world.group_size(Group::Tensor);
        let split = site.filter(|_| tensor_parts > 1);
        let stored = match (split, &shape) {
            (None, Some(shape)) => self.inner.get_with_hints_dtype(shape.clone(), name, hints, dtype)?,
            _ => self.inner.get_unchecked_dtype(name, dtype)?,
        };
        if !stored.dtype().is_float() {
            return Ok(stored);
        }
        let whole = stored.dims().to_vec();
        let cut = match split {
            Some((dim, _)) => {
                let length = whole[dim] / tensor_parts;
                Some(Cut { dim, start: self.world.coordinates().tensor * length, length })
            }
            None => None,
        };
        let slice = match cut {
            Some(cut) => stored.narrow(cut.dim, cut.start, cut.length)?,
            None => stored,
        };
        if let Some(shape) = &shape
            && slice.shape() != shape
        {
            return Err(candle_core::Error::UnexpectedShape {
                msg: format!("{name}, cut to this rank's tensor-parallel slice"),
                expected: shape.clone(),
                got: slice.shape().clone(),
            });
        }
        let weight = site.is_some_and(|(_, weight)| weight);
        let sharded = weight && self.world.shards_parameters();
        let (handed, piece, hook) = if sharded {
            self.shard(name, &slice, whole, cut)?
        } else {
            let kept = self.keep(name, &slice)?;
            let hook = (weight && cut.is_some()).then(|| Hook::split(name, &self.world, cut));
            (kept, Piece { whole, cut, shard: None }, hook)
        };
        if let Some(hook) = hook {
            register(&handed, hook, &self.registered);
        }
        if self.varmap.is_some() && (piece.cut.is_some() || piece.shard.is_some()) {
            self.world.place(name, piece);
        }
        // fallback: a poisoned lock only says another thread panicked holding it.
        self.held.lock().unwrap_or_else(PoisonError::into_inner).insert(name.to_owned(), handed.clone());
        Ok(handed)
    }

    /// Keeps this rank's shard of `slice`, the projection `name`, registers
    /// it with the shard service, and hands out a placeholder of the slice's
    /// shape whose one value is never read.
    fn shard(
        &self,
        name: &str,
        slice: &Tensor,
        whole: Vec<usize>,
        cut: Option<Cut>,
    ) -> candle_core::Result<(Tensor, Piece, Option<Arc<Hook>>)> {
        let position = self.world.coordinates().data;
        let counts = equal_counts(slice.elem_count(), self.world.group_size(Group::Data));
        let start: usize = counts[..position].iter().sum();
        let own = slice.flatten_all()?.narrow(0, start, counts[position])?;
        let kept = self.keep(name, &own)?;
        // `World::service` answers on every joined rank, and a run shards
        // its parameters only across joined ranks.
        let service = self.world.service().expect("a sharded run's ranks are joined");
        let index = service.register(kept.clone());
        let shard = ShardOf { index, counts, position };
        let placeholder = Tensor::zeros(1, slice.dtype(), slice.device())?.broadcast_as(slice.dims())?;
        let hook = Hook::sharded(name, &self.world, cut, &shard, slice.dims(), kept, self.varmap.is_some());
        Ok((placeholder, Piece { whole, cut, shard: Some(shard) }, Some(hook)))
    }
}

impl SimpleBackend for Parallel {
    fn get(&self, shape: Shape, name: &str, hints: Init, dtype: DType, _: &Device) -> candle_core::Result<Tensor> {
        self.read(name, Some(shape), hints, dtype)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, _: &Device) -> candle_core::Result<Tensor> {
        self.read(name, None, Init::Const(f64::default()), dtype)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.inner.contains_tensor(name)
    }
}

/// A builder over `inner`'s weights, at its dtype and on its device, that
/// splits and shards them as `world` says and registers every trained one
/// in `varmap` (none for a frozen copy, `varmap` `None`), with the hooks of
/// every projection it split or sharded.
pub(crate) fn parallel_builder(
    inner: VarBuilder<'static>,
    varmap: Option<&VarMap>,
    world: &World,
    architecture: &Architecture,
) -> (VarBuilder<'static>, Registered) {
    let (dtype, device) = (inner.dtype(), inner.device().clone());
    let registered = Registered::default();
    let backend = Parallel {
        inner,
        varmap: varmap.cloned(),
        world: world.clone(),
        sites: Sites::of(architecture),
        registered: registered.clone(),
        held: Mutex::new(HashMap::new()),
    };
    (VarBuilder::from_backend(Box::new(backend), dtype, device), registered)
}

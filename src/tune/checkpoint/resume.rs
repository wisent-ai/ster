//! Reading the checkpoint `--resume` names back into a run, refusing one
//! another run wrote.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use wisent_errors::Fallible as Result;
use dane::Value;

use super::optimizer::{AdamW, Moments, Tracked};
use super::save::{MANIFEST, rank_file};
use super::{Durable, KIND, LATEST, MESH_FIELDS, Position, STATE, State, TENSORS};
use crate::failures::{
    file, refuse,
    tune::checkpoint::LATEST_INVALID,
    tune::resume::{
        FOREIGN_RUN, KIND_FOREIGN, NO_CHECKPOINT, STATE_FORM, STATE_MISSING, TENSOR_ABSENT,
        TENSOR_DTYPE, TENSOR_EXTRA, TENSOR_UNFIT,
    },
};

/// One fingerprint field as a refusal names it.
fn described(value: Option<&Value>) -> String {
    match value {
        Some(value) => value.to_string(),
        None => "not recorded".to_owned(),
    }
}

impl Durable {
    /// Read the checkpoint `--resume` names into `optimizer` and answer where
    /// the run stands, refusing a checkpoint of another run.
    pub(crate) fn load(
        &self,
        optimizer: &mut AdamW,
        fingerprint: &BTreeMap<String, Value>,
    ) -> Result<Option<Position>> {
        let Some(directory) = &self.resume else {
            return Ok(None);
        };
        // A run directory this host does not hold is the one its checkpoints
        // were sent to off the host (offsite.rs).
        let held = directory
            .try_exists()
            .map_err(|error| file::read::refusal("the --resume directory", directory, &error))?;
        if !held {
            super::offsite::fetch(directory)?;
        }
        let Some(checkpoint) = latest(directory)? else {
            let pointer = directory.join(LATEST);
            return Err(refuse(
                &NO_CHECKPOINT,
                &[
                    ("directory", &directory.display().to_string()),
                    ("directory_state", &file::state(directory)),
                    ("pointer", &pointer.display().to_string()),
                    ("state", &file::state(&pointer)),
                ],
            ));
        };
        let shown = checkpoint.display().to_string();
        let state_path = checkpoint.join(STATE);
        let bytes = fs::read(&state_path).map_err(|error| {
            file::read::refusal_or(&STATE_MISSING, "the checkpoint state", &state_path, &error)
        })?;
        let state: State = dane::from_slice(&bytes).map_err(|error| {
            file::json::refusal("the checkpoint state", STATE_FORM, &state_path, &error)
        })?;
        if state.kind != KIND {
            return Err(refuse(
                &KIND_FOREIGN,
                &[
                    ("path", &state_path.display().to_string()),
                    ("kind", &format!("{:?}", state.kind)),
                ],
            ));
        }
        // A sharded checkpoint holds what each rank held, in a file of each
        // rank's own; a whole one every tensor whole, cut to this rank's
        // piece as it is read, so a whole one resumes on any mesh and the
        // fields that say how its run was split are not compared.
        let manifest = checkpoint.join(MANIFEST);
        let sharded = manifest
            .try_exists()
            .map_err(|error| file::read::refusal("the checkpoint's manifest", &manifest, &error))?;
        let compared = |field: &&String| sharded || !MESH_FIELDS.contains(&field.as_str());
        let fields: BTreeSet<&String> =
            fingerprint.keys().chain(state.fingerprint.keys()).filter(compared).collect();
        let differing: Vec<String> = fields
            .into_iter()
            .filter(|field| fingerprint.get(*field) != state.fingerprint.get(*field))
            .map(|field| {
                format!(
                    "{field} was {} and is {}",
                    described(state.fingerprint.get(field)),
                    described(fingerprint.get(field))
                )
            })
            .collect();
        if !differing.is_empty() {
            return Err(refuse(
                &FOREIGN_RUN,
                &[("checkpoint", &shown), ("differing", &differing.join("; "))],
            ));
        }
        let world = optimizer.world.clone();
        let tensors_path = if sharded { checkpoint.join(rank_file(world.rank())) } else { checkpoint.join(TENSORS) };
        let tensors_shown = tensors_path.display().to_string();
        // Read onto the CPU and moved to each tensor's device as it is set,
        // so a rank that holds only the moments it owns never holds every
        // moment on its device, even for a moment.
        let mut stored = tensory::safetensors::load(&tensors_path, &tensory::Device::Cpu)
            .map_err(|error| {
                file::tensors::read_refusal("the checkpoint's tensors", &tensors_path, &error)
            })?;
        for (tensor, Tracked { var, moments, .. }) in &optimizer.tracked {
            let (first, second) = match moments {
                Some(Moments { first, second }) => (Some(first), Some(second)),
                None => (None, None),
            };
            let piece = if sharded { None } else { world.piece(tensor) };
            for (part, target) in [("var", Some(var)), ("first", first), ("second", second)] {
                let key = format!("{part}/{tensor}");
                let values = [
                    ("checkpoint", shown.as_str()),
                    ("path", tensors_shown.as_str()),
                    ("key", key.as_str()),
                ];
                let Some(value) = stored.remove(&key) else {
                    // A rank's own file holds no moment another rank owns.
                    if sharded && target.is_none() {
                        continue;
                    }
                    return Err(refuse(&TENSOR_ABSENT, &values));
                };
                // A moment another rank owns is read by that rank.
                let Some(target) = target else {
                    continue;
                };
                let value = match &piece {
                    Some(piece) if value.dims() == piece.whole.as_slice() => piece.cut_from(&value)?,
                    Some(piece) => {
                        let stored = format!("{:?} {:?}", value.dims(), value.dtype());
                        let trained = format!("{:?} {:?}", piece.whole, target.dtype());
                        let mut values = values.to_vec();
                        values.extend([("stored", stored.as_str()), ("trained", trained.as_str())]);
                        return Err(refuse(&TENSOR_UNFIT, &values));
                    }
                    None => value,
                };
                value.to_device(target.device()).and_then(|moved| target.set(&moved)).map_err(|error| {
                    let stored = format!("{:?} {:?}", value.dims(), value.dtype());
                    let trained = format!("{:?} {:?}", target.dims(), target.dtype());
                    let mut values = values.to_vec();
                    values.extend([("stored", stored.as_str()), ("trained", trained.as_str())]);
                    if value.dims() != target.dims() {
                        refuse(&TENSOR_UNFIT, &values)
                    } else if value.dtype() != target.dtype() {
                        refuse(&TENSOR_DTYPE, &values)
                    } else {
                        file::tensors::read_refusal("the checkpoint's tensors", &tensors_path, &error)
                    }
                })?;
            }
        }
        if let Some(extra) = stored.keys().next() {
            return Err(refuse(
                &TENSOR_EXTRA,
                &[
                    ("checkpoint", &shown),
                    ("path", &tensors_shown),
                    ("key", extra),
                ],
            ));
        }
        optimizer.rates = state.rates;
        crate::workflow::progress(format!(
            "resuming from {} at step {}",
            checkpoint.display(),
            state.position.step
        ));
        Ok(Some(state.position))
    }
}

/// The step directory `directory`'s `latest` names, or `None` when nothing
/// is there to read. `latest` names one checkpoint beside it, never a path
/// outside the run's output; the same check protects both restoration and
/// predecessor removal.
pub(super) fn latest(directory: &Path) -> Result<Option<PathBuf>> {
    let pointer = directory.join(LATEST);
    let shown = pointer.display().to_string();
    let name = match fs::read_to_string(&pointer) {
        Ok(name) => name,
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            return Ok(None);
        }
        Err(error) => {
            return Err(file::read::refusal("the latest pointer", &pointer, &error));
        }
    };
    let name = name.trim();
    let mut components = Path::new(name).components();
    if !name.starts_with("step-")
        || !matches!(components.next(), Some(std::path::Component::Normal(_)))
        || components.next().is_some()
    {
        return Err(refuse(
            &LATEST_INVALID,
            &[
                ("pointer", &shown),
                ("name", &format!("{name:?}")),
                ("directory", &directory.display().to_string()),
            ],
        ));
    }
    Ok(Some(directory.join(name)))
}

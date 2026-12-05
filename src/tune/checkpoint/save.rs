//! Writing a checkpoint: a unique attempt directory, flushed to the disk and
//! renamed into place, named in `latest`, and its predecessor removed.
//!
//! A rename is atomic in the namespace, not on the disk: without a flush, a
//! power cut after it can leave the new name pointing at file bytes the disk
//! never stored, or `latest` naming a checkpoint whose directory entry was
//! lost. So every file is synced before the rename that publishes it, and
//! the directory holding each rename is synced after it, before the next
//! step relies on it (POSIX `fsync`; on macOS Rust's `sync_all` asks for
//! `F_FULLFSYNC`, which reaches the platter rather than the drive cache).
//!
//! A checkpoint is written whole by rank 0, every tensor and moment put
//! back together from the ranks' slices and shards, or with
//! `--sharded-checkpoint` as one file per rank of what that rank holds,
//! beside a manifest of how each tensor is cut (`Durable::save_sharded`). Either
//! holds the f32 master weights the optimizer steps; a cast to the source's
//! dtype happens only when the trained weights are exported.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use wisent_errors::Fallible as Result;
use tensory::Tensor;
use dane::{Value, json};

use super::optimizer::AdamW;
use super::resume::latest;
use super::{Durable, KIND, LATEST, Position, STATE, State, TENSORS};
use crate::distributed::Group;
use crate::failures::{file, refuse, tune::checkpoint::CLOCK_UNREADABLE};

/// The manifest a sharded checkpoint describes its files and its tensors'
/// cuts in.
pub(super) const MANIFEST: &str = "manifest.json";

/// The file rank `rank` writes its part of a sharded checkpoint to.
pub(super) fn rank_file(rank: usize) -> String {
    format!("rank-{rank}.safetensors")
}

/// What a refusal says is left when no checkpoint of this step was written.
const UNCHANGED: &str = "no checkpoint of this step was written, and latest names the checkpoint it named before";

/// A checkpoint being written: the directory it goes in, its name, and the
/// attempt directory it is written into before it is renamed into place.
pub(super) struct Attempt {
    pub directory: PathBuf,
    pub name: String,
    pub partial: PathBuf,
}

impl Attempt {
    /// What a refusal says is left once the attempt directory exists.
    pub(super) fn kept(&self) -> String {
        format!("the unfinished attempt {} is left behind; {UNCHANGED}", self.partial.display())
    }

    /// The attempt named `name` in `directory`.
    pub(super) fn named(directory: &Path, name: String) -> Self {
        let partial = directory.join(format!(".{name}.partial"));
        Self { directory: directory.to_owned(), name, partial }
    }
}

impl Durable {
    /// The directory `--checkpoint` names: a checkpoint is written only when
    /// [`Durable::due`] says one is due, which it says only with one.
    pub(super) fn directory(&self) -> &Path {
        let (directory, _) = self.checkpoint.as_ref().expect("a checkpoint is due only when --checkpoint names a directory");
        directory
    }

    /// Creates the attempt directory of a checkpoint of `step`, under a
    /// name no earlier attempt took.
    pub(super) fn begin(&self, step: usize) -> Result<Attempt> {
        let directory = self.directory();
        // lifetime: the run's --checkpoint directory, the operator's to keep or remove.
        fs::create_dir_all(directory).map_err(|error| {
            file::write::refusal("creating", "the checkpoint directory", directory, UNCHANGED, &error)
        })?;
        let shown = step.to_string();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|error| refuse(&CLOCK_UNREADABLE, &[("step", &shown), ("error", &error.to_string())]))?
            .as_nanos();
        let attempt = Attempt::named(directory, format!("step-{step}-{}-{nonce}", std::process::id()));
        // lifetime: the checkpoint attempt, renamed into the checkpoint when published; the run's --checkpoint-dir is the operator's.
        fs::create_dir(&attempt.partial).map_err(|error| {
            file::write::refusal("creating", "the checkpoint attempt", &attempt.partial, UNCHANGED, &error)
        })?;
        Ok(attempt)
    }

    /// Writes a checkpoint of `tensors`, every trained tensor and moment
    /// whole by name, at `position`, after the steps whose rates are
    /// `rates`; called only on the rank that writes.
    pub(crate) fn save(
        &self,
        tensors: &HashMap<String, Tensor>,
        rates: &[f64],
        fingerprint: &std::collections::BTreeMap<String, Value>,
        position: &Position,
    ) -> Result<()> {
        let attempt = self.begin(position.step)?;
        let tensors_path = attempt.partial.join(TENSORS);
        tensory::safetensors::save(tensors, &tensors_path).map_err(|error| {
            file::tensors::write_refusal("the checkpoint's tensors", &tensors_path, &attempt.kept(), &error)
        })?;
        sync(&tensors_path, "the checkpoint's tensors", &attempt.kept())?;
        let state = State {
            kind: KIND.to_owned(),
            written_by: format!("{} {}", crate::names::PROGRAM, env!("CARGO_PKG_VERSION")),
            fingerprint: fingerprint.clone(),
            position: position.clone(),
            rates: rates.to_vec(),
        };
        publish(&attempt, &state, position.step)
    }
}

/// Writes `state` into `attempt`, renames it into place, names it in
/// `latest`, and removes the checkpoint `latest` named before.
pub(super) fn publish(attempt: &Attempt, state: &State, step: usize) -> Result<()> {
    let (directory, kept) = (&attempt.directory, attempt.kept());
    let state_path = attempt.partial.join(STATE);
    // lifetime: the state inside the checkpoint attempt, kept with the checkpoint until a later one replaces it.
    fs::write(&state_path, crate::json::pretty(state).into_bytes()).map_err(|error| {
        file::write::refusal("writing", "the checkpoint's state", &state_path, &kept, &error)
    })?;
    sync(&state_path, "the checkpoint's state", &kept)?;
    sync(&attempt.partial, "the checkpoint attempt", &kept)?;
    let finished = directory.join(&attempt.name);
    fs::rename(&attempt.partial, &finished).map_err(|error| {
        let action = format!("renaming {} into place as", attempt.partial.display());
        file::write::refusal(&action, "the checkpoint", &finished, &kept, &error)
    })?;
    sync(directory, "the checkpoint directory", &kept)?;
    let previous = latest(directory)?;
    let unnamed = format!(
        "checkpoint {} is written but latest still names the checkpoint before it, which --resume {} continues from",
        finished.display(),
        directory.display()
    );
    let pointer = directory.join(format!(".{}.{LATEST}.partial", attempt.name));
    // lifetime: the draft of the latest pointer, renamed over latest at once.
    fs::write(&pointer, &attempt.name).map_err(|error| {
        file::write::refusal("writing", "the draft of the latest pointer", &pointer, &unnamed, &error)
    })?;
    sync(&pointer, "the draft of the latest pointer", &unnamed)?;
    let named = directory.join(LATEST);
    fs::rename(&pointer, &named).map_err(|error| {
        let action = format!("renaming {} into place as", pointer.display());
        file::write::refusal(&action, "the latest pointer", &named, &unnamed, &error)
    })?;
    // The predecessor goes only once the pointer naming its successor is
    // on the disk, so no crash leaves latest naming a removed checkpoint.
    let published = format!(
        "latest names checkpoint {}, and that name may not have reached the disk; the checkpoint it replaced is kept",
        finished.display()
    );
    sync(directory, "the checkpoint directory", &published)?;
    if let Some(previous) = previous.filter(|previous| *previous != finished) {
        fs::remove_dir_all(&previous).map_err(|error| {
            let left = format!(
                "checkpoint {} is written and named in latest, so --resume continues from it; the one it replaced is still there",
                finished.display()
            );
            file::write::refusal("removing", "the checkpoint latest named before", &previous, &left, &error)
        })?;
    }
    crate::workflow::progress(format!("checkpoint {} written at step {step}", finished.display()));
    // Only a checkpoint latest names is sent, so what is off the host is
    // always one a run can continue from.
    super::offsite::send(directory, &finished);
    Ok(())
}

impl Durable {
    /// Every rank's part of a checkpoint written with `--sharded-checkpoint`
    /// at `position`: rank 0 names the attempt, every rank writes the
    /// tensors and moments it holds into a file of its own there, and once
    /// every rank's is on the disk rank 0 writes the manifest and the state
    /// and publishes the checkpoint. Every rank calls it.
    pub(crate) fn save_sharded(
        &self,
        optimizer: &AdamW,
        fingerprint: &std::collections::BTreeMap<String, Value>,
        position: &Position,
    ) -> Result<()> {
        let world = &optimizer.world;
        let phase = format!("writing the sharded checkpoint of step {}", position.step);
        let begun = if world.writes() { Some(self.begin(position.step)?) } else { None };
        // fallback: a rank that writes nothing sends an empty name and receives the writer's.
        let name = world.broadcast_text(begun.map(|attempt| attempt.name).unwrap_or_default(), &phase)?;
        let attempt = Attempt::named(self.directory(), name);
        let mut tensors = HashMap::new();
        for (tensor, tracked) in &optimizer.tracked {
            tensors.insert(format!("var/{tensor}"), tracked.var.as_tensor().clone());
            if let Some(moments) = &tracked.moments {
                tensors.insert(format!("first/{tensor}"), moments.first.as_tensor().clone());
                tensors.insert(format!("second/{tensor}"), moments.second.as_tensor().clone());
            }
        }
        let path = attempt.partial.join(rank_file(world.rank()));
        tensory::safetensors::save(&tensors, &path).map_err(|error| {
            file::tensors::write_refusal("this rank's part of the checkpoint", &path, &attempt.kept(), &error)
        })?;
        sync(&path, "this rank's part of the checkpoint", &attempt.kept())?;
        world.barrier(Group::World, &phase)?;
        if !world.writes() {
            return Ok(());
        }
        let mesh = world.mesh();
        let described: dane::Map<String, Value> = optimizer
            .tracked
            .keys()
            .map(|tensor| {
                let piece = world.piece(tensor);
                let described = json!({
                    "whole": piece.as_ref().map(|piece| piece.whole.clone()),
                    "cut_dim": piece.as_ref().and_then(|piece| piece.cut).map(|cut| cut.dim),
                    "shard_counts": piece.as_ref().and_then(|piece| piece.shard.as_ref()).map(|shard| shard.counts.clone()),
                });
                (tensor.clone(), described)
            })
            .collect();
        let files: Vec<String> = (0..world.size()).map(rank_file).collect();
        let manifest = json!({
            "kind": KIND,
            "mesh": {"data": mesh.data, "tensor": mesh.tensor},
            "shard_parameters": world.shards_parameters(),
            "files": files,
            "tensors": described,
        });
        let manifest_path = attempt.partial.join(MANIFEST);
        // lifetime: the manifest inside the checkpoint attempt, kept with the checkpoint until a later one replaces it.
        fs::write(&manifest_path, crate::json::pretty(&manifest).into_bytes()).map_err(|error| {
            file::write::refusal("writing", "the checkpoint's manifest", &manifest_path, &attempt.kept(), &error)
        })?;
        sync(&manifest_path, "the checkpoint's manifest", &attempt.kept())?;
        let state = State {
            kind: KIND.to_owned(),
            written_by: format!("{} {}", crate::names::PROGRAM, env!("CARGO_PKG_VERSION")),
            fingerprint: fingerprint.clone(),
            position: position.clone(),
            rates: optimizer.rates.clone(),
        };
        publish(&attempt, &state, position.step)
    }
}

/// Flushes `path` — a file just written, or a directory whose entries were
/// just created or renamed — to the disk; `left` is what a refusal says the
/// directory holds.
pub(super) fn sync(path: &Path, what: &str, left: &str) -> Result<()> {
    fs::File::open(path)
        .and_then(|opened| opened.sync_all())
        .map_err(|error| file::write::refusal("syncing", what, path, left, &error))
}

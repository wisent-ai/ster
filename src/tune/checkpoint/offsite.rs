//! A run's checkpoints kept off the host that wrote them, so a run outlives
//! its host: once `latest` names a finished checkpoint, rank 0 sends its
//! files to Stado's object store under `stado://ster/runs/<id>/<step>/`,
//! then `latest` itself, then removes what an earlier checkpoint of the run
//! left there. The run's id is its checkpoint directory's name. A `--resume`
//! whose directory this host does not hold fetches the newest checkpoint
//! from there into it first.
//!
//! What is asked of Stado, each a command its `--help` lists: `stado storage
//! put URI FILE --json`, `stado storage get URI FILE`, `stado storage objects
//! NAMESPACE PREFIX --json` (`{"objects": [{"uri", …}]}`) and `stado storage
//! rm URI`.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

use dane::Value;
use wisent_errors::Fallible as Result;

use super::LATEST;
use crate::failures::{refuse, tune::resume::CHECKPOINT_UNFETCHED};

/// The object store namespace a run's checkpoints are kept in.
const NAMESPACE: &str = crate::own_id!();

/// The run `directory` holds the checkpoints of: its name.
fn run_id(directory: &Path) -> Option<String> {
    directory.file_name().map(|name| name.to_string_lossy().into_owned())
}

/// The key, inside [`NAMESPACE`], of `rest` of run `id`.
fn key(id: &str, rest: &str) -> String {
    format!("runs/{id}/{rest}")
}

fn uri(id: &str, rest: &str) -> String {
    format!("stado://{NAMESPACE}/{}", key(id, rest))
}

/// What one Stado command printed, or why it did not succeed.
fn stado(args: &[&str]) -> std::result::Result<Vec<u8>, String> {
    // Stado in its own order: STADO_BIN, else `stado` on PATH, else the installed one.
    let program = stado_program::program();
    let output = stado_wait::output(Command::new(&program).args(args).stdin(Stdio::null()))
        .map_err(|error| format!("{} cannot be run: {error}", program.display()))?;
    if output.status.success() {
        return Ok(output.stdout);
    }
    Err(format!(
        "`stado {}` ended {}: {}",
        args.join(" "),
        output.status,
        String::from_utf8_lossy(&output.stderr).trim()
    ))
}

/// The URI of every object Stado keeps under `prefix` of [`NAMESPACE`].
fn listed(prefix: &str) -> std::result::Result<Vec<String>, String> {
    let printed = stado(&["storage", "objects", NAMESPACE, prefix, "--json"])?;
    let listing: Value = dane::from_slice(&printed)
        .map_err(|error| format!("`stado storage objects --json` printed what is not JSON: {error}"))?;
    let Some(objects) = listing["objects"].as_array() else {
        return Err(format!("`stado storage objects --json` printed no objects: {listing}"));
    };
    objects
        .iter()
        .map(|object| object["uri"].as_str().map(str::to_owned).ok_or_else(|| format!("a listed object names no uri: {object}")))
        .collect()
}

/// Sends the finished `checkpoint` of the run `directory` holds, then its
/// `latest`, then removes what earlier checkpoints of the run left. A send
/// that fails is said and the run goes on: the checkpoint is on this host,
/// and the next one is sent whole again.
pub(super) fn send(directory: &Path, checkpoint: &Path) {
    let (Some(id), Some(step)) = (run_id(directory), run_id(checkpoint)) else {
        return;
    };
    match sent(&id, &step, directory, checkpoint) {
        Ok(files) => crate::workflow::progress(format!(
            "checkpoint {} sent off this host to {} ({files} files)",
            checkpoint.display(),
            uri(&id, &format!("{step}/"))
        )),
        Err(why) => crate::workflow::progress(format!(
            "checkpoint {} is on this host only, not sent to {}: {why}; the next checkpoint is sent whole",
            checkpoint.display(),
            uri(&id, "")
        )),
    }
}

fn sent(id: &str, step: &str, directory: &Path, checkpoint: &Path) -> std::result::Result<usize, String> {
    let entries = fs::read_dir(checkpoint).map_err(|error| format!("reading {}: {error}", checkpoint.display()))?;
    let mut files = usize::MIN;
    for entry in entries {
        let entry = entry.map_err(|error| format!("reading {}: {error}", checkpoint.display()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path().display().to_string();
        stado(&["storage", "put", &uri(id, &format!("{step}/{name}")), &path, "--json"])?;
        files += 1;
    }
    let pointer = directory.join(LATEST).display().to_string();
    stado(&["storage", "put", &uri(id, LATEST), &pointer, "--content-type", "text/plain", "--json"])?;
    // Removed only once latest names the one just sent, so the store never
    // holds a latest naming a checkpoint it lacks.
    let kept = (uri(id, &format!("{step}/")), uri(id, LATEST));
    for stale in listed(&key(id, ""))? {
        if stale.starts_with(&kept.0) || stale == kept.1 {
            continue;
        }
        stado(&["storage", "rm", &stale])?;
    }
    Ok(files)
}

/// Fetches into `directory`, which this host does not hold, the newest
/// checkpoint the run of that name sent off its host, and `latest` naming
/// it. Both are fetched into an attempt directory beside it, renamed into
/// place whole, so a fetch cut short leaves no `directory` and the next
/// `--resume` fetches again.
pub(super) fn fetch(directory: &Path) -> Result<()> {
    let shown = directory.display().to_string();
    // fallback: a directory with no name (`/`) names no run, and the store answers that no such run is kept.
    let id = run_id(directory).unwrap_or_default();
    let source = uri(&id, "");
    let refused = |error: String| refuse(&CHECKPOINT_UNFETCHED, &[("directory", &shown), ("source", &source), ("error", &error)]);
    let named = stado(&["storage", "get", &uri(&id, LATEST), "-"]).map_err(&refused)?;
    let step = String::from_utf8_lossy(&named).trim().to_owned();
    if !step.starts_with("step-") || step.contains('/') {
        return Err(refused(format!("its latest names {step:?}, which is not a checkpoint of a run")));
    }
    let prefix = uri(&id, &format!("{step}/"));
    let objects = listed(&key(&id, &format!("{step}/"))).map_err(&refused)?;
    // One attempt a process: the ranks of one host may each fetch at once.
    let attempt = directory.with_file_name(format!(".{id}.fetching-{}", std::process::id()));
    let held = attempt.join(&step);
    // lifetime: this process's fetch attempt, renamed into the run's checkpoint directory below, or removed when another rank renamed its copy first
    fs::create_dir_all(&held).map_err(|error| refused(format!("creating {}: {error}", held.display())))?;
    for object in &objects {
        // fallback: never taken: objects listed under the prefix begin with it
        let name = object.strip_prefix(&prefix).unwrap_or(object);
        if name.is_empty() || name.contains('/') {
            return Err(refused(format!("{object} is not a file of checkpoint {step}")));
        }
        let path = held.join(name).display().to_string();
        stado(&["storage", "get", object, &path]).map_err(&refused)?;
    }
    let pointer = attempt.join(LATEST);
    // lifetime: inside the fetch attempt, renamed with it into the run's checkpoint directory
    fs::write(&pointer, &step).map_err(|error| refused(format!("writing {}: {error}", pointer.display())))?;
    if let Err(error) = fs::rename(&attempt, directory) {
        // Another rank of this host fetched it first: its copy is the same checkpoint.
        let latest = directory.join(LATEST);
        let fetched_first = latest
            .try_exists()
            .map_err(|examining| refused(format!("examining {}: {examining}", latest.display())))?;
        if !fetched_first {
            return Err(refused(format!("renaming {} to {shown}: {error}", attempt.display())));
        }
        // discarded: an attempt folder left behind is cleared on the next fetch
        let _ = fs::remove_dir_all(&attempt);
    }
    crate::workflow::progress(format!("fetched checkpoint {step} of run {id} from {source} into {shown}"));
    Ok(())
}

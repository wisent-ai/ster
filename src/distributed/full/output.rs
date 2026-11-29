//! Writing a full-parameter run's trained weights as an ordinary checkpoint
//! directory: every tensor of the source's weight files, the trained ones
//! replaced and cast back to the dtype the source stored them in, beside the
//! source's own config, tokenizer and chat template — what `--model` takes,
//! and what a merge writes (src/tune/artifact/merge).
//!
//! The names are checked before the first step: a trained weight is the
//! tensor the decoder asked for by its Transformers name, and a release
//! that stores its tensors under names of its own (Mistral's format,
//! HY-V4's) would leave a trained weight with nowhere to go, which is
//! better heard before a run than after it.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::PoisonError;

use wisent_errors::Fallible as Result;
use candle_core::{Device, Tensor};
use candle_nn::VarMap;
use dane::{Map, Value, json};

use crate::distributed::World;

use crate::failures::{
    file, refuse,
    tune::full::{FULL_GGUF, FULL_UNSTORED},
};
use crate::runtime::{Checkpoint, Layout};

/// What every safetensors header describes as a whole rather than as a
/// tensor, named by the format (huggingface/safetensors, "Format").
const METADATA: &str = "__metadata__";

/// What a safetensors header is, as a refusal of an unreadable one says.
const HEADER_FORM: &str = "a safetensors header: a JSON object keyed by tensor name";

/// The checkpoint a full-parameter run trains and writes back.
pub struct FullSource {
    checkpoint: Checkpoint,
    model: String,
}

impl FullSource {
    /// The checkpoint `model` at `revision` resolves to, refused when it is
    /// one GGUF file: its tensors are quantized, and a full-parameter run
    /// writes every weight back as its source stored it.
    pub fn resolve(model: &str, revision: Option<&str>) -> Result<Self> {
        let checkpoint = Checkpoint::resolve(model, revision)?;
        if checkpoint.layout == Layout::Gguf {
            let files: Vec<String> = checkpoint
                .weights
                .iter()
                .map(|path| path.display().to_string())
                .collect();
            return Err(refuse(&FULL_GGUF, &[("model", model), ("files", &files.join(", "))]));
        }
        Ok(Self {
            checkpoint,
            model: model.to_owned(),
        })
    }

    /// Refuses a trained weight `varmap` holds that the source's weight
    /// files store under no name of that form, before the first step.
    pub(super) fn check_names(&self, varmap: &VarMap) -> Result<()> {
        let stored = stored_names(&self.checkpoint.weights)?;
        // fallback: a poisoned lock only says another thread panicked holding it.
        let named = varmap.data().lock().unwrap_or_else(PoisonError::into_inner);
        let mut trained: Vec<&String> = named.keys().collect();
        trained.sort();
        match trained.into_iter().find(|name| !stored.contains(*name)) {
            Some(name) => Err(self.unstored(name, stored.len(), Path::new("the --output directory"))),
            None => Ok(()),
        }
    }

    fn unstored(&self, name: &str, stored: usize, output: &Path) -> wisent_errors::Fault {
        refuse(
            &FULL_UNSTORED,
            &[
                ("model", &self.model),
                ("output", &output.display().to_string()),
                ("name", name),
                ("stored", &stored.to_string()),
            ],
        )
    }
}

/// The tensor names every one of `paths`, safetensors files, stores, read
/// from their headers alone: a `u64` length, little-endian, then that many
/// bytes of JSON.
fn stored_names(paths: &[PathBuf]) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for path in paths {
        let unreadable = |error: std::io::Error| file::read::refusal("a weight file", path, &error);
        let mut opened = File::open(path).map_err(unreadable)?;
        let mut length = [u8::MIN; size_of::<u64>()];
        opened.read_exact(&mut length).map_err(unreadable)?;
        let length = usize::try_from(u64::from_le_bytes(length)).map_err(|error| {
            unreadable(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        })?;
        let mut header = vec![u8::MIN; length];
        opened.read_exact(&mut header).map_err(unreadable)?;
        let parsed: Map<String, Value> = dane::from_slice(&header).map_err(|error| {
            file::json::refusal("a weight file's header", HEADER_FORM, path, &error)
        })?;
        names.extend(parsed.into_iter().map(|(name, _)| name).filter(|name| name != METADATA));
    }
    Ok(names)
}

/// Writes the weights `varmap` trained, put together whole from every
/// rank's slices and shards, into `output` as a checkpoint of `source`'s
/// shape, and answers the document a trainer answers: the path written,
/// the files in it, and the run's `report`. Every rank of `world` calls it;
/// rank 0 writes, and every other rank answers the path and its report.
pub fn write_full(source: &FullSource, varmap: &VarMap, world: &World, output: &Path, report: Value) -> Result<Value> {
    let phase = format!("gathering the trained weights onto rank 0 to write {}", output.display());
    let Some(trained) = crate::distributed::whole_weights(world, varmap, &phase)? else {
        return Ok(json!({ "path": output.display().to_string(), "report": report }));
    };
    let written = write_whole(source, &trained, output)?;
    Ok(json!({
        "path": output.display().to_string(),
        "files": written,
        "report": report,
    }))
}

/// Writes `trained`, every trained weight whole in its f32 master copy, into
/// `output` as a checkpoint of `source`'s shape, each cast to the dtype the
/// source stored it in — the one place a full-parameter run casts its
/// weights — and answers the files written.
pub(crate) fn write_whole(source: &FullSource, trained: &BTreeMap<String, Tensor>, output: &Path) -> Result<Vec<String>> {
    let cpu = Device::Cpu;
    let mut tensors = crate::tune::read_tensors(&source.checkpoint, &source.model, &cpu)?;
    let stored = tensors.len();
    for (name, whole) in trained {
        let Some(original) = tensors.get(name) else {
            return Err(source.unstored(name, stored, output));
        };
        let dtype = original.dtype();
        let cast = whole.to_device(&cpu)?.to_dtype(dtype)?;
        tensors.insert(name.clone(), cast);
    }
    Ok(crate::tune::write_checkpoint(&source.checkpoint, output, &tensors)?.files)
}

//! import.rs — a PEFT LoRA adapter directory read into a Ster adapter.
//!
//! The reverse of [`super::export`]: PEFT's `lora_A.weight` and
//! `lora_B.weight` of a module are a Ster pair's `a` and `b` unchanged, its
//! `lora_alpha` and `r` the pair's alpha and rank, `use_rslora` Ster's
//! rank-stabilized scale and `use_dora` with `lora_magnitude_vector` Ster's
//! weight-decomposed adapter. Each module is matched to the projection it
//! adapts through the same per-architecture placement export and merge use,
//! so an adapter trained by `peft` on a base Ster loads becomes an adapter
//! `generate`, `serve`, `merge` and `export` read like one Ster trained.
//!
//! What a Ster adapter cannot carry is refused by name rather than dropped:
//! a trained bias, `modules_to_save`, `fan_in_fan_out` weights, another PEFT
//! method, a tensor that adapts no projection, and pairs that do not cover
//! every target at every layer they adapt.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use wisent_errors::Fallible as Result;
use tensory::{Device, Tensor};
use dane::{ToData, Value, json};

use super::fit::Fit;
use crate::failures::{
    file, refuse,
    tune::import::{CONFIG_FIELD, GGUF_UNIMPORTABLE, PEFT_UNSUPPORTED, SITES_UNEVEN, WEIGHTS_UNPLACED},
};
use crate::{lora, workflow};

/// The prefix PEFT puts before every adapted module's checkpoint path.
const PEFT_ROOT: &str = "base_model.model";
/// PEFT's two files.
const CONFIG: &str = "adapter_config.json"; // decision-file: the PEFT adapter format's own file name
const WEIGHTS: &str = "adapter_model.safetensors";

#[derive(Debug, Clone, ToData)]
pub struct ImportReport {
    pub model: String,
    pub model_revision: Option<String>,
    /// The PEFT directory read.
    pub source: String,
    pub output: String,
    pub format: &'static str,
    pub rank: usize,
    pub alpha: f64,
    pub rank_stabilized: bool,
    pub decomposed: bool,
    pub targets: Vec<String>,
    pub layers: Vec<usize>,
    pub tensors: usize,
}

/// Reads the PEFT LoRA adapter in `directory`, trained for `model`, and
/// writes it as a Ster adapter at `output`, its sidecar beside it.
pub fn import_peft(model: &str, revision: Option<&str>, directory: &Path, output: &Path) -> Result<ImportReport> {
    let shown = directory.display().to_string();
    let config_path = directory.join(CONFIG);
    let text = fs::read_to_string(&config_path)
        .map_err(|error| file::read::refusal("the PEFT adapter's configuration", &config_path, &error))?;
    let config: Value = dane::from_str(&text)
        .map_err(|error| file::json::refusal("the PEFT adapter's configuration", "a JSON object", &config_path, &error))?;
    let field = |name: &str, state: &str, meaning: &str, value: String| {
        refuse(
            &CONFIG_FIELD,
            &[("path", &shown), ("field", name), ("state", state), ("meaning", meaning), ("value", &value)],
        )
    };
    let unsupported = |name: &str, value: String, why: &str| {
        refuse(&PEFT_UNSUPPORTED, &[("path", &shown), ("field", name), ("value", &value), ("why", why)])
    };
    let read = |name: &str| config.get(name).filter(|value| !matches!(value, Value::Null));
    if let Some(kind) = read("peft_type").and_then(Value::as_str).filter(|kind| *kind != "LORA") {
        return Err(unsupported("peft_type", format!("{kind:?}"), "is a LoRA adapter, and this is another PEFT method"));
    }
    let rank = match read("r") {
        Some(value) => value
            .as_u64()
            .filter(|rank| *rank > 0)
            .ok_or_else(|| field("r", "states", "the rank of every pair", value.to_string()))? as usize,
        None => return Err(field("r", "lacks", "the rank of every pair", "absent".to_owned())),
    };
    let alpha = match read("lora_alpha") {
        Some(value) => value
            .as_f64()
            .filter(|alpha| alpha.is_finite() && *alpha > 0.0)
            .ok_or_else(|| field("lora_alpha", "states", "the numerator of every pair's scale", value.to_string()))?,
        None => return Err(field("lora_alpha", "lacks", "the numerator of every pair's scale", "absent".to_owned())),
    };
    // fallback: a flag the artifact does not state is off
    let flag = |name: &str| read(name).and_then(Value::as_bool).unwrap_or_default();
    if let Some(bias) = read("bias").and_then(Value::as_str).filter(|bias| *bias != "none") {
        return Err(unsupported("bias", format!("{bias:?}"), "trains no bias"));
    }
    if flag("fan_in_fan_out") {
        return Err(unsupported("fan_in_fan_out", "true".to_owned(), "holds factors laid out [outputs, inputs] only"));
    }
    if let Some(saved) = read("modules_to_save").and_then(Value::as_array).filter(|saved| !saved.is_empty()) {
        return Err(unsupported("modules_to_save", Value::from(saved.clone()).to_string(), "trains low-rank pairs and no whole module"));
    }
    // fallback: PEFT writes use_rslora and use_dora as false when off, and an
    // older adapter_config.json written before they existed means them off.
    let (rank_stabilized, decomposed) = (flag("use_rslora"), flag("use_dora"));

    let weights_path = directory.join(WEIGHTS);
    let held = tensory::safetensors::load(&weights_path, &Device::Cpu)
        .map_err(|error| file::tensors::read_refusal("the PEFT adapter's weights", &weights_path, &error))?;

    let fit = Fit { step: "importing", path: directory, model };
    let source = fit.source(revision, &GGUF_UNIMPORTABLE)?;
    let layer_count = source.config.num_hidden_layers;
    let mut tensors: BTreeMap<String, Tensor> = BTreeMap::new();
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut sites: BTreeSet<(usize, lora::Target)> = BTreeSet::new();
    for layer in 0..layer_count {
        for target in lora::Target::ALL {
            // A projection stored fused or transposed has no PEFT module of
            // its own, so no PEFT pair can name it.
            let Some(placement) = source.architecture.placement(target, layer, &source.config) else { continue };
            if placement.blocks.is_some() || placement.transposed {
                continue;
            }
            let module = placement.tensor.trim_end_matches(".weight");
            let a = format!("{PEFT_ROOT}.{module}.lora_A.weight");
            let b = format!("{PEFT_ROOT}.{module}.lora_B.weight");
            let (Some(a_tensor), Some(b_tensor)) = (held.get(&a), held.get(&b)) else { continue };
            let (a_name, b_name) = lora::Adapter::tensor_names(layer, target);
            tensors.insert(a_name, a_tensor.clone());
            tensors.insert(b_name, b_tensor.clone());
            let magnitude = format!("{PEFT_ROOT}.{module}.lora_magnitude_vector");
            if let Some(vector) = held.get(&magnitude) {
                tensors.insert(lora::Adapter::magnitude_name(layer, target), vector.clone());
                used.insert(magnitude);
            }
            used.insert(a);
            used.insert(b);
            sites.insert((layer, target));
        }
    }
    // Every tensor of the file is a pair Ster placed, or the import would
    // write an adapter that does less than the one it was given.
    if let Some(name) = held.keys().filter(|name| !used.contains(*name)).min() {
        return Err(refuse(
            &WEIGHTS_UNPLACED,
            &[("path", &shown), ("model", model), ("name", name), ("count", &held.len().to_string())],
        ));
    }
    let layers: Vec<usize> = sites.iter().map(|(layer, _)| *layer).collect::<BTreeSet<_>>().into_iter().collect();
    let targets: Vec<lora::Target> = lora::Target::ALL
        .into_iter()
        .filter(|target| sites.iter().any(|(_, held)| held == target))
        .collect();
    let target_names: Vec<&str> = targets.iter().map(|target| target.name()).collect();
    let listed: Vec<String> = layers.iter().map(usize::to_string).collect();
    for &layer in &layers {
        for &target in &targets {
            if !sites.contains(&(layer, target)) {
                return Err(refuse(
                    &SITES_UNEVEN,
                    &[
                        ("path", &shown),
                        ("targets", &target_names.join(",")),
                        ("layers", &listed.join(",")),
                        ("target", target.name()),
                        ("layer", &layer.to_string()),
                        ("sites", &sites.len().to_string()),
                        ("expected", &(layers.len() * targets.len()).to_string()),
                    ],
                ));
            }
        }
    }
    let model_revision = revision.map(str::to_owned).or_else(|| source.checkpoint.revision.clone());
    let artifact = lora::Artifact {
        schema_version: lora::ARTIFACT_SCHEMA_VERSION,
        product: "ster".to_owned(),
        kind: lora::Kind::Adapter,
        model: model.to_owned(),
        model_revision: model_revision.clone(),
        rank,
        alpha,
        rank_stabilized,
        decomposed,
        targets: targets.clone(),
        layers: layers.clone(),
        hidden_size: source.config.hidden_size,
        train: json!({
            "imported": {
                "format": "peft",
                "from": shown,
                "base_model_name_or_path": read("base_model_name_or_path").cloned(),
            }
        }),
        vision: None,
        vision_modules: Vec::new(),
        tensors,
    };
    // The sidecar's own checks (every pair present, shaped and finite, every
    // magnitude of a decomposed adapter) and the widths of this base's
    // projections, before anything is written.
    artifact.validate()?;
    artifact.validate_widths(lora::Widths::for_decoder(&source.config, &source.architecture))?;
    artifact.save(output)?;
    workflow::progress(format!("wrote {} pairs to {}", sites.len(), output.display()));
    Ok(ImportReport {
        model: model.to_owned(),
        model_revision,
        source: shown,
        output: output.display().to_string(),
        format: "peft",
        rank,
        alpha,
        rank_stabilized,
        decomposed,
        targets: target_names.iter().map(|name| (*name).to_owned()).collect(),
        layers,
        tensors: artifact.tensors.len(),
    })
}

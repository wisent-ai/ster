//! A steering artifact as llama.cpp's control vector, and back.
//!
//! A control vector is a GGUF file whose `general.architecture` is
//! `controlvector`, holding one F32 tensor `direction.N` per layer it steers
//! and `controlvector.model_hint` (the model's `model_type`) and
//! `controlvector.layer_count` as metadata — what repeng's `export_gguf`
//! and llama.cpp's `cvector-generator` write and `llama-cli
//! --control-vector-scaled` reads. llama.cpp counts layers from 1 and adds
//! `direction.N` to the output of its N-th layer, which is Ster's layer
//! N − 1: a Ster direction at layer `l` is written as `direction.{l + 1}`,
//! and read back so.
//!
//! An artifact's directions are unit-length and are written so; the
//! strength is llama.cpp's `--control-vector-scaled` scale. A control vector
//! read back is made unit-length like every artifact, the length each
//! direction had kept in its metadata, so the same per-layer strengths can
//! be given again with `--strength layer:value`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use wisent_errors::Fallible as Result;
use tensory::quantized::{GgmlDType, QTensor, gguf_file};
use tensory::{Device, Tensor};
use dane::ToData;

use crate::{
    artifact::{LayerVector, SteeringArtifact},
    failures::{
        file, refuse,
        workflow::interop::{CONTROL_LAYER, CONTROL_UNREADABLE, CONTROL_WIDTH},
    },
    runtime::Runtime,
};

/// What `general.architecture` names in a control vector.
const ARCHITECTURE: &str = "controlvector";

/// What exporting an artifact wrote.
#[derive(Debug, Clone, ToData)]
pub struct ControlExport {
    pub artifact: String,
    pub output: String,
    pub model_hint: String,
    /// The `direction.N` tensors written, in order.
    pub tensors: Vec<String>,
}

/// Writes `artifact` to `output` as a control vector of a model whose
/// `model_type` is `model_hint`.
pub fn export_control_vector(artifact: &SteeringArtifact, shown: &str, model_hint: &str, output: &Path) -> Result<ControlExport> {
    let mut quantized = Vec::with_capacity(artifact.vectors.len());
    for vector in &artifact.vectors {
        let name = format!("direction.{}", vector.layer + 1);
        let tensor = Tensor::from_vec(vector.values.clone(), vector.values.len(), &Device::Cpu)?;
        quantized.push((name, QTensor::quantize(&tensor, GgmlDType::F32)?));
    }
    let architecture = gguf_file::Value::String(ARCHITECTURE.to_owned());
    let hint = gguf_file::Value::String(model_hint.to_owned());
    let count = gguf_file::Value::U32(artifact.vectors.len() as u32);
    let metadata = [
        ("general.architecture", &architecture),
        ("controlvector.model_hint", &hint),
        ("controlvector.layer_count", &count),
    ];
    let tensors: Vec<(&str, &QTensor)> = quantized.iter().map(|(name, tensor)| (name.as_str(), tensor)).collect();
    let left = "no control vector was written";
    if let Some(parent) = output.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        // lifetime: the directory of the control vector the operator names, kept as theirs.
        std::fs::create_dir_all(parent).map_err(|error| {
            file::write::refusal("creating the directory of", "the control vector", output, left, &error)
        })?;
    }
    // lifetime: the control vector file the operator names, kept until the operator removes it.
    let mut written = File::create(output)
        .map_err(|error| file::write::refusal("writing", "the control vector", output, left, &error))?;
    gguf_file::write(&mut written, &metadata, &tensors)?;
    Ok(ControlExport {
        artifact: shown.to_owned(),
        output: output.display().to_string(),
        model_hint: model_hint.to_owned(),
        tensors: quantized.into_iter().map(|(name, _)| name).collect(),
    })
}

/// Reads the control vector at `path` as a steering artifact of
/// `runtime`'s model for `trait_name`.
pub fn import_control_vector(runtime: &Runtime, path: &Path, trait_name: &str) -> Result<SteeringArtifact> {
    let shown = path.display().to_string();
    let unreadable = |error: String| refuse(&CONTROL_UNREADABLE, &[("path", &shown), ("error", &error)]);
    let opened = File::open(path).map_err(|error| file::read::refusal("the control vector", path, &error))?;
    let mut reader = BufReader::new(opened);
    let content = gguf_file::Content::read(&mut reader).map_err(|error| unreadable(error.to_string()))?;
    match content.metadata.get("general.architecture") {
        Some(gguf_file::Value::String(architecture)) if architecture == ARCHITECTURE => {}
        Some(other) => return Err(unreadable(format!("its general.architecture is {other:?}, not {ARCHITECTURE}"))),
        None => return Err(unreadable("it states no general.architecture".to_owned())),
    }
    let hidden = runtime.hidden_size();
    let count = runtime.layer_count();
    let model = runtime.model_id.clone();
    // In layer order, which a name's number gives and its text would not.
    let mut directions: BTreeMap<usize, (String, Vec<f32>)> = BTreeMap::new();
    for name in content.tensor_infos.keys() {
        // discarded: a name that is no direction index is left out
        let Some(index) = name.strip_prefix("direction.").and_then(|index| index.parse::<usize>().ok()) else {
            continue;
        };
        if index == 0 || index > count {
            return Err(refuse(
                &CONTROL_LAYER,
                &[("path", &shown), ("model", &model), ("tensor", name), ("index", &index.to_string()), ("count", &count.to_string())],
            ));
        }
        let values = content
            .tensor(&mut reader, name, &Device::Cpu)
            .and_then(|tensor| tensor.dequantize(&Device::Cpu))
            .and_then(|tensor| tensor.flatten_all())
            .and_then(|tensor| tensor.to_vec1::<f32>())
            .map_err(|error| unreadable(format!("{name}: {error}")))?;
        if values.len() != hidden {
            return Err(refuse(
                &CONTROL_WIDTH,
                &[
                    ("path", &shown),
                    ("model", &model),
                    ("tensor", name),
                    ("found", &values.len().to_string()),
                    ("hidden", &hidden.to_string()),
                ],
            ));
        }
        directions.insert(index - 1, (name.clone(), values));
    }
    if directions.is_empty() {
        return Err(unreadable("it holds no direction.N tensor".to_owned()));
    }
    let mut lengths = Vec::with_capacity(directions.len());
    let vectors = directions
        .into_iter()
        .map(|(layer, (_, values))| {
            let length = values.iter().map(|value| value * value).sum::<f32>().sqrt();
            lengths.push(format!("{layer}:{length}"));
            // A zero direction steers nothing at any strength; it is kept as
            // it is rather than divided by its zero length.
            let values = if length > 0.0 { values.iter().map(|value| value / length).collect() } else { values };
            LayerVector { layer, values, train_margin: Default::default(), train_accuracy: Default::default() }
        })
        .collect();
    let mut artifact = SteeringArtifact::new(
        model,
        runtime.revision.clone(),
        trait_name.to_owned(),
        "control-vector".to_owned(),
        hidden,
        vectors,
        runtime.precision(),
        runtime.chat_status(),
    );
    artifact.metadata.insert("control_vector".to_owned(), shown);
    artifact.metadata.insert("direction_lengths".to_owned(), lengths.join(","));
    if let Some(gguf_file::Value::String(hint)) = content.metadata.get("controlvector.model_hint") {
        artifact.metadata.insert("model_hint".to_owned(), hint.clone());
    }
    Ok(artifact)
}

/// How many `direction.N` tensors the control vector at `path` holds, read
/// without a model, or why it is no control vector.
pub fn control_vector_directions(path: &Path) -> std::result::Result<usize, String> {
    let opened = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let content = gguf_file::Content::read(&mut BufReader::new(opened)).map_err(|error| format!("{}: {error}", path.display()))?;
    match content.metadata.get("general.architecture") {
        Some(gguf_file::Value::String(architecture)) if architecture == ARCHITECTURE => {}
        _ => return Err(format!("{}: its general.architecture is not {ARCHITECTURE}", path.display())),
    }
    Ok(content.tensor_infos.keys().filter(|name| name.starts_with("direction.")).count())
}

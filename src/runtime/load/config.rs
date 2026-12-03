//! Reading a checkpoint's config file into the JSON the family reading
//! expects: Python's non-finite literals made JSON, a Mistral-format
//! `params.json` put in the Transformers shape, and a multimodal config's
//! language model taken out of its wrapper.

use std::{fs, path::Path};

use wisent_errors::Fallible as Result;
use dane::{Map, Value};

use crate::failures::model::{config_malformed, config_not_object, config_unreadable};

use crate::model::keys::stated;
use super::mistral::{self, Layout};

/// The decoder's config as Transformers would state it, and the prefix its
/// weights sit below.
pub(super) fn read(path: &Path, layout: Layout) -> Result<(Value, &'static str)> {
    let bytes = fs::read(path).map_err(|error| config_unreadable(path, &error))?;
    let outer: Value = dane::from_slice(&finite_literals(&bytes))
        .map_err(|error| config_malformed(path, &error))?;
    if !outer.is_object() {
        return Err(config_not_object(path, &outer));
    }
    Ok(match layout {
        Layout::Transformers | Layout::Gguf => language_model(outer, path)?,
        Layout::Mistral => (mistral::transformers_config(outer, path)?, ""),
    })
}

/// The config with Python's non-finite float literals replaced by `null`.
///
/// Transformers writes configs with Python's `json`, which emits `Infinity`,
/// `-Infinity` and `NaN` for non-finite floats (Mamba-2's unbounded
/// `time_step_limit` is `[0.0, Infinity]`). JSON has no such tokens, so they
/// are rewritten — outside strings only — to `null`, which every reader of
/// such a key takes as "not stated". Bytes without them are returned as they
/// are.
fn finite_literals(bytes: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    const LITERALS: [&[u8]; 3] = [b"-Infinity", b"Infinity", b"NaN"];
    let mut output: Option<Vec<u8>> = None;
    let mut in_string = false;
    let mut escaped = false;
    let mut index: usize = Default::default();
    while index < bytes.len() {
        let byte = bytes[index];
        if in_string {
            match (escaped, byte) {
                (true, _) => escaped = false,
                (false, b'\\') => escaped = true,
                (false, b'"') => in_string = false,
                _ => {}
            }
        } else if byte == b'"' {
            in_string = true;
        } else if let Some(literal) = LITERALS
            .iter()
            .find(|literal| bytes[index..].starts_with(literal))
        {
            let written = output.get_or_insert_with(|| bytes[..index].to_vec());
            written.extend_from_slice(b"null");
            index += literal.len();
            continue;
        }
        if let Some(written) = output.as_mut() {
            written.push(byte);
        }
        index += 1;
    }
    match output {
        Some(written) => std::borrow::Cow::Owned(written),
        None => std::borrow::Cow::Borrowed(bytes),
    }
}

/// The language model's config inside a multimodal one, and the prefix its
/// weights sit below.
///
/// Gemma 3's image-text checkpoints (`model_type` `gemma3`), Mistral 3's
/// (`mistral3`, Ministral 3), Llama 4's (`llama4`), Kimi-K2.5's (`kimi_k25`),
/// Kimi-K3's (`kimi_k3`) and MiniMax-M3's (`minimax_m3_vl`) nest the text
/// decoder's config under `text_config` and its weights under
/// `language_model`; Gemma 4's (`gemma4`, `gemma4_unified`), Qwen3.5's
/// (`qwen3_5`, `qwen3_5_moe`), MuseGlimmer's (`muse_glimmer`) and HyperCLOVA
/// X Vision V2's (`hyperclovax_vision_v2`) nest them the same way under
/// `model.language_model`, the head at the root or beside the decoder;
/// Step3's (`step3_vl`) nest the config the same way and keep the text
/// weights at the root. Inkling's (`inkling_mm_model`) nest the config
/// under `text_config` and the weights under `model.llm` (see
/// [`inkling_text`]). The vision and audio towers beside it are never
/// read. The keys the nested config leaves to the outer one
/// (`eos_token_id`, `bos_token_id`, `tie_word_embeddings`,
/// `quantization_config`) are copied in. Any other config is returned as it
/// is, with no prefix.
fn language_model(outer: Value, path: &Path) -> Result<(Value, &'static str)> {
    const INHERITED: [&str; 4] = [
        "eos_token_id",
        "bos_token_id",
        "tie_word_embeddings",
        "quantization_config",
    ];
    // A model_type that is no string is refused by name once the family is
    // chosen; here it names no wrapper.
    let wrapper = outer.get("model_type").and_then(Value::as_str);
    let prefix = match wrapper {
        Some("gemma3" | "mistral3" | "llama4" | "kimi_k25" | "kimi_k3" | "minimax_m3_vl") => {
            "language_model"
        }
        Some(
            "gemma3n"
            | "gemma4"
            | "gemma4_unified"
            | "qwen3_5"
            | "qwen3_5_moe"
            | "muse_glimmer"
            | "hyperclovax_vision_v2"
            | "glm5_next",
        ) => "model.language_model",
        Some("step3_vl") => "",
        Some("inkling_mm_model") => "model.llm",
        _ => return Ok((outer, "")),
    };
    let inkling = wrapper == Some("inkling_mm_model");
    let Some(inner) = stated::<&Map<String, Value>>(&outer, "text_config", path)? else {
        return Ok((outer, ""));
    };
    let mut inner = Value::Object(inner.clone());
    if inkling {
        inkling_text(&mut inner);
    }
    if let Some(object) = inner.as_object_mut() {
        for key in INHERITED {
            if let (false, Some(value)) = (object.contains_key(key), outer.get(key)) {
                object.insert(key.to_owned(), value.clone());
            }
        }
    }
    Ok((inner, prefix))
}

/// Inkling's text config as Transformers' `InklingTextConfig` reads it.
/// Thinking Machines' own config names no `model_type`, states the dense
/// feed-forward's width as `dense_intermediate_size` and the experts' as
/// `intermediate_size`, and the short convolutions' as
/// `sconv_kernel_size`; Transformers' converted config states
/// `intermediate_size`, `moe_intermediate_size` and `conv_kernel_size`.
/// The expert width is the stored one (`shared_w13_weight` of
/// Inkling-Small is `[2, 4096, 4096]`, twice its `intermediate_size`
/// 2048).
fn inkling_text(inner: &mut Value) {
    let Some(object) = inner.as_object_mut() else {
        return;
    };
    object
        .entry("model_type")
        .or_insert_with(|| Value::from("inkling_text"));
    if let Some(dense) = object.remove("dense_intermediate_size") {
        if let Some(experts) = object.insert("intermediate_size".to_owned(), dense) {
            object.entry("moe_intermediate_size").or_insert(experts);
        }
    }
    if let Some(kernel) = object.remove("sconv_kernel_size") {
        object.entry("conv_kernel_size").or_insert(kernel);
    }
}

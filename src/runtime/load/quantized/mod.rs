//! A checkpoint quantized by GPTQ, AWQ or MXFP4, dequantized as its weights
//! are mapped: every weight the decoder asks for is read, unpacked and
//! scaled back to a dense tensor in the run's dtype under the name it asks
//! for, so every family loads, steers and reads a quantized checkpoint as it
//! does the one it was quantized from — at that checkpoint's memory, not the
//! quantization's.
//!
//! The layouts are each quantizer's own:
//!
//! - GPTQ (AutoGPTQ, Transformers' `GPTQConfig`), 4 or 8 bits: `qweight`
//!   `[in / (32 / bits), out]` int32 packing consecutive inputs low bits
//!   first; `qzeros` `[groups, out / (32 / bits)]` int32 packing consecutive
//!   outputs; `scales` `[groups, out]` f16; `g_idx` `[in]` int32, each
//!   input's group (absent: input / group_size). A weight is `scale ·
//!   (q − (zero + 1))`, the zero stored one less, as every `gptq` checkpoint
//!   format before `gptq_v2` stores it, and `scale · (q − zero)` in
//!   `gptq_v2`.
//! - AWQ GEMM (AutoAWQ), 4 bits: `qweight` `[in, out / 8]` and `qzeros`
//!   `[groups, out / 8]` int32 packing eight outputs in AWQ's order (nibble
//!   k holds output 8·c + [0, 2, 4, 6, 1, 3, 5, 7][k]); `scales` `[groups,
//!   out]` f16. A weight is `scale · (q − zero)`.
//! - MXFP4 (GPT-OSS's experts): `{name}_blocks` `[..., rows, groups, 16]` u8,
//!   two E2M1 values a byte, low nibble first, and `{name}_scales` `[...,
//!   rows, groups]` u8, each an E8M0 power of two biased by 127; the dense
//!   tensor is `[..., rows, groups · 32]`, and a stack of experts (three
//!   axes or more) has its last two axes swapped, as Transformers'
//!   `convert_moe_packed_tensors` lays GPT-OSS's experts.
//!
//! A tensor stored dense (norms, embeddings, the head, biases) is read as
//! it is.

use std::path::{Path, PathBuf};

use wisent_errors::Fallible as Result;
use tensory::{DType, Device, Shape, Tensor, safetensors::MmapedSafetensors};
use neurony::{Init, var_builder::SimpleBackend};
use dane::Value;

use crate::failures::{
    model::config::{QUANTIZED, QUANTIZED_SETTING, QUANTIZED_TENSOR},
    refuse, refuse_candle,
};

/// How a checkpoint is quantized, as its config's `quantization_config`
/// states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantization {
    Gptq { bits: u32, group_size: Option<usize>, zero_offset: bool },
    Awq { group_size: usize },
    Mxfp4,
}

impl Quantization {
    /// The quantization `raw` (the decoder config) states, `None` for a
    /// config that states none; refused for a method Ster does not
    /// dequantize, and for settings it does not.
    pub fn read(raw: &Value, path: &Path) -> Result<Option<Self>> {
        let Some(stated) = raw.get("quantization_config") else {
            return Ok(None);
        };
        let shown = path.display().to_string();
        let stated_text = stated.to_string();
        // fallback: a config naming no quant_method says so
        let method = stated.get("quant_method").and_then(Value::as_str).unwrap_or("an unnamed method");
        let setting = |key: &str, value: String, expected: &str| {
            refuse(
                &QUANTIZED_SETTING,
                &[
                    ("path", &shown),
                    ("method", method),
                    ("key", key),
                    ("value", &value),
                    ("expected", expected),
                    ("stated", &stated_text),
                ],
            )
        };
        let group = |key: &str| -> Option<usize> {
            stated.get(key).and_then(Value::as_u64).map(|size| size as usize)
        };
        let bits = stated.get("bits").or_else(|| stated.get("w_bit")).and_then(Value::as_u64);
        // fallback: no bits stated says absent
        let shown_bits = || bits.map_or_else(|| "absent".to_owned(), |bits| bits.to_string());
        match method {
            "gptq" => {
                let bits = match bits {
                    Some(bits @ (4 | 8)) => bits as u32,
                    _ => {
                        return Err(setting("bits", shown_bits(), "bits of 4 or 8, the widths GPTQ packs into int32 evenly"));
                    }
                };
                // `group_size` -1 is one group spanning every input.
                let group_size = match stated.get("group_size").and_then(Value::as_i64) {
                    Some(size) if size > 0 => Some(size as usize),
                    _ => None,
                };
                let zero_offset = stated.get("checkpoint_format").and_then(Value::as_str) != Some("gptq_v2");
                Ok(Some(Self::Gptq { bits, group_size, zero_offset }))
            }
            "awq" => {
                if bits != Some(4) {
                    return Err(setting("bits", shown_bits(), "bits of 4, the only width AWQ packs"));
                }
                // fallback: an AWQ config naming no version is GEMM, AutoAWQ's default
                let version = stated.get("version").and_then(Value::as_str).unwrap_or("gemm");
                if !version.eq_ignore_ascii_case("gemm") {
                    return Err(setting("version", version.to_owned(), "version gemm, the packing order Ster unpacks"));
                }
                let Some(group_size) = group("group_size").or_else(|| group("q_group_size")).filter(|size| *size > 0) else {
                    return Err(setting("group_size", "absent".to_owned(), "a group_size above 0"));
                };
                Ok(Some(Self::Awq { group_size }))
            }
            "mxfp4" => Ok(Some(Self::Mxfp4)),
            _ => Err(refuse(
                &QUANTIZED,
                &[("path", &shown), ("method", method), ("value", stated_text.trim())],
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Gptq { .. } => "gptq",
            Self::Awq { .. } => "awq",
            Self::Mxfp4 => "mxfp4",
        }
    }
}

/// A quantized checkpoint's safetensors, mapped, dequantizing what the
/// decoder asks for.
pub struct Dequantizing {
    files: MmapedSafetensors,
    quantization: Quantization,
    path: PathBuf,
}

impl Dequantizing {
    /// Maps `weights` read-only.
    ///
    /// # Safety
    /// As [`neurony::VarBuilder::from_mmaped_safetensors`]: the files must
    /// not be truncated or rewritten while they are mapped.
    pub unsafe fn open(weights: &[PathBuf], quantization: Quantization) -> tensory::Result<Self> {
        Ok(Self {
            files: unsafe { MmapedSafetensors::multi(weights) }?,
            quantization,
            // fallback: a model with no weights file names none
            path: weights.first().cloned().unwrap_or_default(),
        })
    }

    fn has(&self, name: &str) -> bool {
        self.files.get(name).is_ok()
    }

    /// The tensor `name` stored as its dtype (Debug spelling), shape and
    /// bytes.
    fn raw(&self, name: &str) -> tensory::Result<(String, Vec<usize>, &[u8])> {
        let view = self.files.get(name)?;
        Ok((format!("{:?}", view.dtype()), view.shape().to_vec(), view.data()))
    }

    /// The dense tensor `name` names, dequantized when it is stored
    /// quantized, read as it is otherwise, in F32.
    fn load(&self, name: &str, device: &Device) -> tensory::Result<Tensor> {
        let prefix = name.strip_suffix(".weight");
        match (self.quantization, prefix) {
            (Quantization::Gptq { bits, group_size, zero_offset }, Some(prefix)) if self.has(&format!("{prefix}.qweight")) => {
                self.gptq(name, prefix, bits, group_size, zero_offset, device)
            }
            (Quantization::Awq { group_size }, Some(prefix)) if self.has(&format!("{prefix}.qweight")) => {
                self.awq(name, prefix, group_size, device)
            }
            (Quantization::Mxfp4, _) if self.has(&format!("{name}_blocks")) => self.mxfp4(name, device),
            _ => self.files.load(name, device)?.to_dtype(DType::F32),
        }
    }

    fn misfit(&self, name: &str, part: &str, found: String, expected: String) -> tensory::Error {
        refuse_candle(
            &QUANTIZED_TENSOR,
            &[
                ("path", &self.path.display().to_string()),
                ("name", name),
                ("method", self.quantization.name()),
                ("part", part),
                ("found", &found),
                ("expected", &expected),
            ],
        )
    }

    /// `part` of `name`, an int32 tensor of `rank` dimensions, as 32-bit
    /// words.
    fn words(&self, name: &str, part: &str, rank: usize) -> tensory::Result<(Vec<usize>, Vec<u32>)> {
        let (dtype, shape, bytes) = self.raw(part)?;
        if (dtype != "I32" && dtype != "U32") || shape.len() != rank {
            return Err(self.misfit(name, part, format!("{dtype} {shape:?}"), format!("an int32 tensor of {rank} dimensions")));
        }
        let words = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect();
        Ok((shape, words))
    }

    /// `part` of `name` as F32 values, from F16, BF16 or F32.
    fn floats(&self, name: &str, part: &str) -> tensory::Result<(Vec<usize>, Vec<f32>)> {
        let (dtype, shape, _) = self.raw(part)?;
        if !matches!(dtype.as_str(), "F16" | "BF16" | "F32") {
            return Err(self.misfit(name, part, dtype, "f16, bf16 or f32 scales".to_owned()));
        }
        let values = self
            .files
            .load(part, &Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok((shape, values))
    }
}

impl SimpleBackend for Dequantizing {
    fn get(&self, shape: Shape, name: &str, _: Init, dtype: DType, device: &Device) -> tensory::Result<Tensor> {
        let tensor = self.load(name, device)?;
        if tensor.shape() != &shape {
            return Err(crate::model::misshapen(name, shape, tensor.shape()));
        }
        tensor.to_dtype(dtype)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, device: &Device) -> tensory::Result<Tensor> {
        self.load(name, device)?.to_dtype(dtype)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        if self.has(name) {
            return true;
        }
        match (self.quantization, name.strip_suffix(".weight")) {
            (Quantization::Mxfp4, _) | (_, None) => self.has(&format!("{name}_blocks")),
            (_, Some(prefix)) => self.has(&format!("{prefix}.qweight")),
        }
    }
}

mod formats;

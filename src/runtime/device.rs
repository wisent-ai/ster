//! Where a run computes and in what precision: the two operator words, and
//! what each resolves to on this machine.

use wisent_errors::Fallible as Result;
use candle_core::{DType, Device};
use dane::FromData;

use crate::failures::{
    refuse,
    runtime::device::{BF16_ON_CPU, DEVICE_UNKNOWN, ORDINAL_INVALID, PRECISION_UNKNOWN},
};

/// The refusal of `device`, which this binary was built without.
#[cfg(any(not(feature = "metal"), not(feature = "cuda")))]
fn unbuilt(device: &str) -> wisent_errors::Fault {
    refuse(
        &crate::failures::runtime::device::DEVICE_UNBUILT,
        &[("device", device)],
    )
}

/// The refusal of `device` (`cuda:1`), whose `backend` (`cuda`) this binary
/// carries and whose driver opened no such device.
#[cfg(any(feature = "metal", feature = "cuda"))]
fn unopened(backend: &str, device: &str, error: candle_core::Error) -> wisent_errors::Fault {
    refuse(
        &crate::failures::runtime::device::DEVICE_UNOPENED,
        &[("backend", backend), ("device", device), ("error", &error.to_string())],
    )
}

/// What `--device` writes before a CUDA device's ordinal: `cuda:1`.
const CUDA_ORDINAL: &str = "cuda:";

/// A request body names it as the same word `--device` takes; an unknown one
/// is refused while the body is read, with the sentence `parse` writes.
#[derive(Debug, Clone, Copy, FromData)]
#[data(try_from = "String")]
pub enum DeviceChoice {
    Cpu,
    Metal,
    /// A CUDA device by its ordinal as the driver counts the devices it
    /// shows this process (`CUDA_VISIBLE_DEVICES` filters and renumbers
    /// them): `cuda` is the first, `cuda:N` the one at N counted from zero.
    Cuda(usize),
}

impl DeviceChoice {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "cpu" => Ok(Self::Cpu),
            "metal" => Ok(Self::Metal),
            "cuda" => Ok(Self::Cuda(Default::default())),
            _ => match value.strip_prefix(CUDA_ORDINAL) {
                Some(ordinal) => cuda(value, ordinal),
                None => Err(refuse(&DEVICE_UNKNOWN, &[("value", &format!("{value:?}"))])),
            },
        }
    }

    pub(super) fn resolve(self) -> Result<Device> {
        match self {
            Self::Cpu => Ok(Device::Cpu),
            Self::Metal => {
                #[cfg(feature = "metal")]
                {
                    Device::new_metal(0).map_err(|error| unopened("metal", "metal", error))
                }
                #[cfg(not(feature = "metal"))]
                {
                    Err(unbuilt("metal"))
                }
            }
            Self::Cuda(ordinal) => {
                #[cfg(feature = "cuda")]
                {
                    let device = format!("{CUDA_ORDINAL}{ordinal}");
                    Device::new_cuda(ordinal).map_err(|error| unopened("cuda", &device, error))
                }
                #[cfg(not(feature = "cuda"))]
                {
                    // Without the backend no ordinal is opened; the refusal
                    // names the feature the build lacks.
                    let _ = ordinal;
                    Err(unbuilt("cuda"))
                }
            }
        }
    }
}

/// The CUDA device `value` names by `ordinal`, the text after `cuda:`, or
/// the refusal of an ordinal that is no whole number.
fn cuda(value: &str, ordinal: &str) -> Result<DeviceChoice> {
    match ordinal.parse::<usize>() {
        Ok(index) => Ok(DeviceChoice::Cuda(index)),
        Err(error) => Err(refuse(
            &ORDINAL_INVALID,
            &[
                ("value", &format!("{value:?}")),
                ("ordinal", &format!("{ordinal:?}")),
                ("error", &error.to_string()),
            ],
        )),
    }
}

impl TryFrom<String> for DeviceChoice {
    type Error = wisent_errors::Fault;
    fn try_from(value: String) -> Result<Self> {
        Self::parse(&value)
    }
}

/// The dtype the frozen base weights are mapped at.
///
/// Not the dtype of anything a run trains: adapters, a reward head, and every
/// optimizer moment stay in F32 whatever this says. Half precision here buys
/// two bytes per base weight instead of four — a checkpoint that ships in
/// bf16 currently costs twice its own file size to load — and on Metal it
/// reaches the half-precision matmul path the hardware has and F32 does not.
///
/// `q8` and `q4` hold the decoder's projection weights quantized to Ggml's
/// Q8_0 and Q4_0 blocks (`crate::model::quantized_weights`) with everything
/// else, activations included, at F32: a base a quarter or an eighth of its
/// F32 size for training adapters against (QLoRA's split).
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromData)]
#[data(try_from = "String")]
pub enum Precision {
    F32,
    F16,
    Bf16,
    Q8,
    Q4,
}

impl Precision {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            "q8" => Ok(Self::Q8),
            "q4" => Ok(Self::Q4),
            _ => Err(refuse(
                &PRECISION_UNKNOWN,
                &[("value", &format!("{value:?}"))],
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }

    /// The block format the projection weights are held in, at a quantized
    /// precision.
    pub fn quantized(self) -> Option<candle_core::quantized::GgmlDType> {
        match self {
            Self::Q8 => Some(candle_core::quantized::GgmlDType::Q8_0),
            Self::Q4 => Some(candle_core::quantized::GgmlDType::Q4_0),
            Self::F32 | Self::F16 | Self::Bf16 => None,
        }
    }

    /// The Candle dtype for `model`'s weights, or a refusal naming the
    /// combination that has no kernel.
    ///
    /// The one refusal here is bf16 on the CPU, and it is a fact about this
    /// Candle build rather than a policy: `cpu_backend`'s matmul accepts F16,
    /// F32 and F64 and returns `unsupported dtype BF16 for op matmul` for
    /// anything else, so a bf16 CPU run does not run slowly — it loads the
    /// whole checkpoint and then fails at the first projection. Saying so at
    /// the flag costs the operator seconds instead of minutes, and names the
    /// half precision that does work on the device they asked for. F16 on the
    /// CPU is real half arithmetic on this class of machine: `gemm` selects a
    /// native `neonfp16` microkernel on aarch64 when the hardware reports the
    /// `fp16` feature.
    pub(super) fn dtype(self, device: &Device, model: &str) -> Result<DType> {
        match (self, device) {
            (Self::F32 | Self::Q8 | Self::Q4, _) => Ok(DType::F32),
            (Self::F16, _) => Ok(DType::F16),
            (Self::Bf16, Device::Cpu) => Err(refuse(&BF16_ON_CPU, &[("model", model)])),
            (Self::Bf16, _) => Ok(DType::BF16),
        }
    }
}

impl TryFrom<String> for Precision {
    type Error = wisent_errors::Fault;
    fn try_from(value: String) -> Result<Self> {
        Self::parse(&value)
    }
}

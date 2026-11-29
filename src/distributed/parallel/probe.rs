//! Checking, before the first step, that every projection a load split or
//! sharded is read through its hook: a decoder that read a weight some
//! other way — a fused tensor cut into views, a transposed copy, a module
//! that multiplies by itself — would compute with a slice as though it were
//! whole, or with a placeholder, and a step would train a weight it never
//! read. One forward pass of two tokens counts the hooks it reached; every
//! rank runs it, so the passes of tensor-parallel ranks meet as a step's do.

use wisent_errors::Fallible as Result;
use candle_core::DType;

use super::hook::Registered;
use crate::failures::{refuse, tune::parallel::PARALLEL_UNREACHED};
use crate::runtime::Runtime;

/// Refuses `runtime`, whose load registered `registered`, when a pass does
/// not reach every hook or its logits are not finite.
pub(crate) fn probe_parallel(runtime: &Runtime, registered: &Registered) -> Result<()> {
    // fallback: a poisoned lock only says another thread panicked holding it.
    let hooks = registered.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    if hooks.is_empty() {
        return Ok(());
    }
    let before: Vec<usize> = hooks.iter().map(|hook| hook.hits()).collect();
    // Two tokens: the shortest sequence in which one token predicts another.
    let ids: [u32; 2] = Default::default();
    let row: &[u32] = &ids;
    let logits = runtime.forward_train_rows(&[row])?;
    let largest = logits.abs()?.max_all()?.to_dtype(DType::F32)?.to_scalar::<f32>()?;
    let finite = largest.is_finite();
    let unread: Vec<&str> = hooks
        .iter()
        .zip(before)
        .filter(|(hook, before)| hook.hits() == *before)
        .map(|(hook, _)| hook.name.as_str())
        .collect();
    if unread.is_empty() && finite {
        return Ok(());
    }
    let listed = if unread.is_empty() { "none".to_owned() } else { unread.join(", ") };
    Err(refuse(
        &PARALLEL_UNREACHED,
        &[
            ("model", &runtime.model_id),
            ("count", &unread.len().to_string()),
            ("total", &hooks.len().to_string()),
            ("unread", &listed),
            ("finite", &finite.to_string()),
        ],
    ))
}

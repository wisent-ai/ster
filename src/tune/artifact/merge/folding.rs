//! One adapter folded into the base weight it updates: the low-rank product
//! added at its scale, and the rows a magnitude rescales put back in place.

use super::*;

/// `weight` with `scale · b @ a` added, in F32, on the rows `blocks` names
/// or the whole tensor; GPT-2's `Conv1D` stores `[inputs, outputs]` while
/// the update is laid out `[outputs, inputs]`, so a `transposed` weight is
/// turned to match and back.
///
/// A weight-decomposed adapter's `magnitude` then rescales each updated row
/// to its length, `m ⊙ (W + ΔW) / ‖W + ΔW‖`, which is the weight its
/// forward pass used: merging a DoRA adapter is exact, as merging a plain
/// one is. On a fused tensor the magnitude's entries `from..from + rows`
/// belong to the rows `row..row + rows` each block names.
pub(super) fn fold(
    weight: &Tensor,
    (a, b, magnitude): (&Tensor, &Tensor, Option<&Tensor>),
    scale: f64,
    blocks: &Option<Vec<(usize, usize, usize)>>,
    transposed: bool,
) -> candle_core::Result<Tensor> {
    let delta = (b.to_dtype(DType::F32)?.matmul(&a.to_dtype(DType::F32)?)? * scale)?;
    let widened = weight.to_dtype(DType::F32)?;
    let widened = if transposed { widened.t()? } else { widened };
    let magnitude = magnitude.map(|magnitude| magnitude.to_dtype(DType::F32)).transpose()?;
    let updated = match blocks {
        None => {
            let summed = (widened + &delta)?;
            match &magnitude {
                Some(magnitude) => rescaled(&summed, magnitude)?,
                None => summed,
            }
        }
        Some(blocks) => blocks.iter().try_fold(widened, |sum, (row, from, rows)| {
            let summed = (sum.narrow(0, *row, *rows)? + delta.narrow(0, *from, *rows)?)?;
            let middle = match &magnitude {
                Some(magnitude) => rescaled(&summed, &magnitude.narrow(0, *from, *rows)?)?,
                None => summed,
            };
            replace_rows(&sum, *row, middle)
        })?,
    };
    if transposed {
        updated.t()?.contiguous()
    } else {
        Ok(updated)
    }
}

/// `rows` with each row rescaled to the length `magnitude` gives it.
fn rescaled(rows: &Tensor, magnitude: &Tensor) -> candle_core::Result<Tensor> {
    let lengths = rows.sqr()?.sum_keepdim(1)?.sqrt()?;
    rows.broadcast_mul(&magnitude.unsqueeze(1)?.broadcast_div(&lengths)?)
}

/// `base` with its rows `offset..offset + middle.rows` replaced by `middle`.
fn replace_rows(base: &Tensor, offset: usize, middle: Tensor) -> candle_core::Result<Tensor> {
    let rows = middle.dim(0)?;
    let total = base.dim(0)?;
    let mut parts = Vec::with_capacity(3);
    if offset > 0 {
        parts.push(base.narrow(0, 0, offset)?);
    }
    parts.push(middle);
    if offset + rows < total {
        parts.push(base.narrow(0, offset + rows, total - offset - rows)?);
    }
    Tensor::cat(&parts, 0)
}

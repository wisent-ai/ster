//! The loss of one supervised example: next-token cross-entropy over the
//! completion only, or over a conversation's target tokens.

use wisent_errors::Fallible as Result;
use candle_core::{DType, IndexOp, Tensor};
use candle_nn::loss;

use crate::runtime::Runtime;

/// `logits` is `[1, n, vocab]`, and the distribution that predicts token `t`
/// sits at the logit position of the token before it. Scoring the completion
/// therefore means the window that starts at the last prompt token and is as
/// long as the completion, against the targets `ids[boundary..]`. A
/// completion needs a prompt token before it, and a token to predict: the
/// trainer refuses an example that encodes without either before its first
/// step, so both hold here.
///
/// A conversation states which tokens are targets, `targets[t]` for token
/// `t` (its assistant turns, and their reasoning unless the run masks it);
/// the loss is the mean over those, read from the positions before them.
pub(super) fn completion_loss(
    logits: &Tensor,
    ids: &[u32],
    boundary: usize,
    targets: Option<&[bool]>,
    runtime: &Runtime,
) -> Result<Tensor> {
    let reaches = boundary > 0 && boundary < ids.len();
    assert!(
        reaches,
        "an example reaches the loss with a prompt token and a completion token"
    );
    let start = boundary - 1;
    let completion = &ids[boundary..];
    let (_, positions, vocab) = logits.dims3()?;
    assert_eq!(
        positions,
        ids.len(),
        "the forward pass answers one position per token"
    );
    // Scored in F32 whatever the base weights are. `cross_entropy` takes the
    // log-softmax of this window, and a half-precision log-softmax over a
    // vocabulary is the one place in this loss where the summation range
    // genuinely does not fit. `to_dtype` is differentiable and returns the
    // gradient in the argument's dtype, so this costs a clone at F32 and
    // nothing else.
    let window = logits
        .i((.., start..start + completion.len(), ..))?
        .reshape((completion.len(), vocab))?
        .to_dtype(DType::F32)?;
    let Some(targets) = targets else {
        let wanted = Tensor::new(completion, runtime.device())?;
        return Ok(loss::cross_entropy(&window, &wanted)?);
    };
    // Row `r` of the window predicts token `boundary + r`.
    let (rows, wanted): (Vec<u32>, Vec<u32>) = (boundary..ids.len())
        .filter(|&token| targets[token])
        .map(|token| ((token - boundary) as u32, ids[token]))
        .unzip();
    let rows = Tensor::new(rows.as_slice(), runtime.device())?;
    let wanted = Tensor::new(wanted.as_slice(), runtime.device())?;
    Ok(loss::cross_entropy(&window.index_select(&rows, 0)?, &wanted)?)
}

//! What one forward pass hands back: the logits its readout asked for, the
//! final residual stream, and the states of the layers it captured.

use super::*;

#[derive(Debug)]
pub struct ForwardOutput {
    /// The vocabulary projection the readout asked for, or `None` when it
    /// asked for none.
    ///
    /// A reward model reads the residual stream and never touches the
    /// vocabulary; on a real checkpoint that projection is the widest matmul
    /// in the pass, so skipping it is worth an `Option` at the two call sites
    /// that unwrap one.
    pub logits: Option<Tensor>,
    /// The residual stream after the final norm, `[batch, sequence, hidden]`.
    ///
    /// Always returned, because a `Tensor` is a handle and returning it costs
    /// a refcount rather than a copy.
    pub hidden: Tensor,
    /// Each captured layer's last-position state, as `train`, `extract` and
    /// every pair read take it.
    pub activations: BTreeMap<usize, Vec<f32>>,
    /// Each captured layer's state at every position, `[sequence, hidden]`,
    /// for a read that scores a text token by token (`ster vector score`).
    /// Empty from a pass that keeps none.
    pub positions: BTreeMap<usize, Tensor>,
}

impl ForwardOutput {
    /// The vocabulary projection of a pass run with `readout`, refused as
    /// `ster.model.decoder.logits-unread` when that readout projected none.
    pub fn into_logits(self, readout: super::super::Readout) -> wisent_errors::Fallible<Tensor> {
        match self.logits {
            Some(logits) => Ok(logits),
            None => Err(crate::failures::refuse(
                &crate::failures::model::decoder::LOGITS_UNREAD,
                &[
                    ("readout", &format!("{readout:?}")),
                    ("hidden", &format!("{:?}", self.hidden.dims())),
                ],
            )),
        }
    }
}

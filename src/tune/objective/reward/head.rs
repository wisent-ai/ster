//! The scalar head itself: how it is created and how it scores a sequence.
//! The loaded judge a policy run reaches for is `RewardModel`, in `judge.rs`.

use wisent_errors::Fallible as Result;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Init, VarMap};

use crate::{failures::tune::run::unallocatable, lora};

/// The scalar head a reward model scores with: one row, `hidden_size` wide.
#[derive(Debug, Clone)]
pub struct RewardHead {
    pub(super) weight: Tensor,
}

impl RewardHead {
    /// A fresh head registered in `varmap`, so one optimizer steps it and the
    /// adapters together.
    ///
    /// Zeroed rather than drawn. A single output row has no symmetry for a
    /// random draw to break, and the Bradley-Terry gradient at zero is
    /// `-(h_chosen - h_rejected) / 2`, which is as far from zero as the two
    /// residual states are from each other — so the head learns immediately
    /// and the run needs no seed of its own.
    pub fn fresh(varmap: &VarMap, hidden: usize, device: &Device, dtype: DType) -> Result<Self> {
        let weight = varmap
            .get(
                (1, hidden),
                lora::REWARD_HEAD_TENSOR,
                Init::Const(0.0),
                dtype,
                device,
            )
            .map_err(|error| unallocatable("the reward head", &[1, hidden], error))?;
        Ok(Self { weight })
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// The score of one sequence, given `[1, sequence, hidden]`.
    ///
    /// The last position is the one that has attended to the whole sequence,
    /// so it is the only position that can score it. A batched pass hands its
    /// rows over one at a time through `batch::row`, already sliced back to
    /// each row's own length, so the last position here is always a real token
    /// and never padding.
    pub fn score(&self, hidden: &Tensor) -> Result<Tensor> {
        let (_, sequence, width) = hidden.dims3()?;
        // A fresh head is registered at the model's width, and a loaded one
        // is refused at any other.
        assert_eq!(
            width,
            self.weight.dim(1)?,
            "a reward head is as wide as the residual stream it reads"
        );
        // Read at the head's own dtype rather than the residual stream's. The
        // head is the smallest parameter in the run — one row — and it is the
        // one that rounds away first, so it is trained in F32 even when the
        // base weights are half. At F32 this is a clone.
        let last = hidden
            .i((0, sequence - 1, ..))?
            .to_dtype(self.weight.dtype())?;
        // An elementwise product folded to a scalar rather than a matmul: the
        // result is one number, and a `[1, hidden] x [hidden, 1]` matmul would
        // reshape twice to say the same thing.
        Ok((last * self.weight.squeeze(0)?)?.sum_all()?)
    }
}

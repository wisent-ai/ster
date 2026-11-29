//! Image features in place of the image tokens: after the token-embedding
//! lookup, the `k`-th position holding the image token, counted row-major
//! across the batch, takes row `k` of the features, as Transformers' LLaVA
//! and PaliGemma `masked_scatter` them (`models/llava/modeling_llava.py`).
//! A gather rather than a scatter, so the gradient reaches both the token
//! embeddings and the features.

use candle_core::{DType, Result, Tensor};

use crate::failures::{model::vision as causes, refuse_candle};

/// The projected features of one pass's images and the token they replace.
/// A decode carries them in its [`Cache`](crate::model::Cache) until the
/// pass that reads the image tokens takes them.
#[derive(Debug, Clone)]
pub struct Images {
    token: u32,
    /// `[image tokens, decoder hidden]`, in the order the tokens come.
    features: Tensor,
}

impl Images {
    pub(crate) fn new(token: u32, features: Tensor) -> Self {
        Self { token, features }
    }

    /// The image token these features replace.
    pub fn token(&self) -> u32 {
        self.token
    }

    /// How many image-token positions these features fill.
    pub fn rows(&self) -> Result<usize> {
        self.features.dim(0)
    }

    /// The feature rows, `[image tokens, decoder hidden]`, in token order:
    /// what a batched decode compares to tell whether two rows read the
    /// same images.
    pub fn features(&self) -> &Tensor {
        &self.features
    }

    /// `embedded` (`[batch, sequence, hidden]`, the embeddings of `tokens`)
    /// with every image-token position replaced by its feature row; refused
    /// when the positions and the rows differ in number.
    pub fn splice(&self, tokens: &Tensor, embedded: &Tensor) -> Result<Tensor> {
        let (batch, sequence, hidden) = embedded.dims3()?;
        let ids: Vec<u32> = tokens.flatten_all()?.to_dtype(DType::U32)?.to_vec1()?;
        let total = batch * sequence;
        let rows = self.rows()?;
        let mut index = Vec::with_capacity(total);
        let mut taken: usize = Default::default();
        for (position, id) in ids.iter().enumerate() {
            if *id == self.token {
                index.push((total + taken) as u32);
                taken += 1;
            } else {
                index.push(position as u32);
            }
        }
        if taken != rows {
            return Err(refuse_candle(
                &causes::TOKENS_UNMATCHED,
                &[
                    ("token", &self.token.to_string()),
                    ("positions", &taken.to_string()),
                    ("rows", &rows.to_string()),
                ],
            ));
        }
        let table = Tensor::cat(
            &[
                embedded.reshape((total, hidden))?,
                self.features.to_dtype(embedded.dtype())?,
            ],
            0,
        )?;
        let index = Tensor::from_vec(index, total, embedded.device())?;
        table
            .index_select(&index, 0)?
            .reshape((batch, sequence, hidden))
    }
}

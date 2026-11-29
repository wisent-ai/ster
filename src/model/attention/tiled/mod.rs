//! Attention in tiles with an online softmax, never forming the score
//! matrix: FlashAttention's forward (Dao et al., 2022, Algorithm 1,
//! https://arxiv.org/abs/2205.14135) and FlashAttention-2's backward (Dao,
//! 2023, Algorithm 2, https://arxiv.org/abs/2307.08691), written in Candle's
//! tensor ops so every device runs them.
//!
//! The scores of one query tile over one key tile are taken exactly as
//! [`Attention::attend`] takes the whole matrix — the divisor, ALiBi's bias,
//! the softcap, then the mask — and folded into a running maximum, a running
//! sum of exponentials and a running weighted sum of values. A sink is one
//! more logit every query starts its running sum with. What a tiled pass
//! keeps for its backward is its output and one log-sum-exp per query; the
//! backward recomputes each tile's scores from them.
//!
//! [`Attention::attend`]: super::Attention

mod backward;
mod cover;
mod kernel;

use std::sync::Arc;

use candle_core::{DType, Tensor};

use super::super::memory::{Stored, Tiles};
use super::super::{Cache, Mode, Readout};
use super::Attention;
use backward::Tiled;
use kernel::Plan;

/// ALiBi's bias on one attention's scores.
#[derive(Debug, Clone)]
pub(in crate::model) struct Alibi {
    /// The slope of each head, `[1, heads, 1, 1]` in F32.
    pub slopes: Tensor,
    /// `-slope · sqrt(distance)` (Step1) rather than `slope · key`.
    pub root: bool,
}

/// Which keys each query may see.
#[derive(Debug, Clone)]
pub(in crate::model) enum Visibility {
    /// Every key: a lone query within its window, or a prompt read whole
    /// under a PrefixLM mask.
    All,
    /// A mask the caller built, `1` where a key is hidden, its last two axes
    /// queries and keys and the rest broadcasting over batch and heads.
    Dense(Tensor),
    /// The cache's rule ([`hidden_key`]) at absolute positions: query `i` is
    /// at `index_pos + i`, key `j` at `j`. Each tile's mask is built when
    /// the tile is partly hidden, and a tile wholly hidden is skipped.
    ///
    /// [`hidden_key`]: super::super::cache::hidden_key
    Causal {
        window: Option<usize>,
        chunk_lookback: Option<usize>,
    },
    /// A right-padded batch's rule, the one [`padded_causal_mask`] writes,
    /// read per row from its length: a real query (below its row's length)
    /// sees what [`Visibility::Causal`] lets it, a filler query every real
    /// key and none past them. No `[batch, queries, keys]` mask is formed.
    ///
    /// [`padded_causal_mask`]: super::attend::padded_causal_mask
    Padded {
        lengths: Vec<usize>,
        window: Option<usize>,
        chunk_lookback: Option<usize>,
    },
}

/// Everything one attention's scores are made of besides its query and
/// keys.
#[derive(Debug, Clone)]
pub(in crate::model) struct Scores {
    pub divisor: f64,
    pub alibi: Option<Alibi>,
    pub softcap: Option<f64>,
    /// One more logit per head, `[1, heads, 1, 1]` in F32, that no value is
    /// read for.
    pub sinks: Option<Tensor>,
    pub visibility: Visibility,
    /// The absolute position of the first query.
    pub index_pos: usize,
}

/// The attention of `query` `[batch, heads, sequence, head_dim]` over `key`
/// and `value` `[batch, key_value_heads, keys, width]` (not repeated), in
/// `tiles`, `[batch, heads, sequence, value_dim]` at the query's dtype.
///
/// Scores and sums are F32 whatever the inputs are, as the whole-matrix
/// path's are. A pass recording a tape attaches the result through
/// [`Tiled`], whose backward recomputes the tiles; a pass that records none
/// keeps nothing.
fn attend(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    scores: Scores,
    tiles: Tiles,
) -> candle_core::Result<Tensor> {
    let input_dtype = query.dtype();
    let tracked = query.track_op() || key.track_op() || value.track_op();
    let query = query.to_dtype(DType::F32)?;
    let key = key.to_dtype(DType::F32)?;
    let value = value.to_dtype(DType::F32)?;
    let plan = Plan::new(scores, tiles, &query, &key, &value)?;
    if !tracked {
        let (output, _) = plan.forward(&query, &key, &value)?;
        return output.to_dtype(input_dtype);
    }
    let (output, logsumexp) = plan.forward(&query.detach(), &key.detach(), &value.detach())?;
    let op = Tiled {
        stored: Stored::new(output),
        logsumexp,
        plan,
    };
    query
        .apply_op3_arc(&key, &value, Arc::new(Box::new(op)))?
        .to_dtype(input_dtype)
}

impl Attention {
    /// [`Attention::attend`] in `tiles`: the same scores, bias, softcap,
    /// sinks and mask, the mask chosen as that function chooses it and read
    /// tile by tile.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tiled(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        window: Option<usize>,
        mask: Option<&Tensor>,
        index_pos: usize,
        cache: &Cache,
        mode: Mode,
        tiles: Tiles,
    ) -> candle_core::Result<Tensor> {
        let (_, _, sequence, _) = query.dims4()?;
        let keys = key.dim(2)?;
        // A padded batch under tiles hands its rows' lengths in the cache
        // instead of a mask (`SteeringLlama::forward_batch`).
        let visibility = match (mask, &cache.lengths) {
            (Some(mask), _) => Visibility::Dense(mask.clone()),
            (None, Some(lengths)) => Visibility::Padded {
                lengths: lengths.clone(),
                window,
                chunk_lookback: cache.chunk_lookback,
            },
            (None, None) if sequence == 1 && window.is_none_or(|window| keys <= window) => {
                Visibility::All
            }
            (None, None)
                if self.prefix_bidirectional
                    && index_pos == 0
                    && mode.readout != Readout::EveryPosition =>
            {
                Visibility::All
            }
            (None, None) => Visibility::Causal {
                window,
                chunk_lookback: cache.chunk_lookback,
            },
        };
        let scores = Scores {
            divisor: self.score_divisor,
            alibi: self.alibi.clone().map(|slopes| Alibi {
                slopes,
                root: self.alibi_root,
            }),
            softcap: self.softcap,
            sinks: self.sinks.clone(),
            visibility,
            index_pos,
        };
        attend(query, key, value, scores, tiles)
    }
}

//! What a forward pass keeps in memory on a long context, and what it
//! recomputes instead.
//!
//! Two settings, both off unless the operator asks:
//!
//! * **Tiled attention** ([`Tiles`]): every grouped-query attention is
//!   computed in tiles of queries and keys with an online softmax, so the
//!   `[queries, keys]` score matrix is never formed, in the forward pass or
//!   in the backward pass (Dao et al., *FlashAttention*, 2022,
//!   https://arxiv.org/abs/2205.14135).
//! * **Activation checkpointing** ([`Memory::checkpoint_activations`]): a
//!   differentiable pass keeps only each layer's input; the backward pass
//!   runs the layer's forward again from it and walks back through that
//!   (Chen et al., *Training Deep Nets with Sublinear Memory Cost*, 2016,
//!   https://arxiv.org/abs/1604.06174).
//!
//! Both are exact to float tolerance: they change the order of the sums a
//! pass takes, never the sums themselves.

mod checkpoint;
mod stored;

use std::num::NonZeroUsize;

use crate::failures::{
    model::memory::{CHECKPOINT_UNSUPPORTED, TILES_UNSUPPORTED},
    refuse,
};

use super::Mode;

pub(super) use checkpoint::checkpointed;
pub(super) use stored::{Stored, stored_cpu, stored_cuda, stored_metal};

/// How many queries and how many keys one tile of tiled attention holds:
/// the largest score block a pass forms is `[batch, heads, queries, keys]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tiles {
    pub queries: NonZeroUsize,
    pub keys: NonZeroUsize,
}

/// What a forward pass keeps for its backward pass, and how it attends.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Memory {
    /// Attend in these tiles (`--attention-query-tile`,
    /// `--attention-key-tile`); `None` forms the whole score matrix, as every
    /// pass did before tiles existed.
    pub tiles: Option<Tiles>,
    /// Keep only each layer's input in a differentiable pass and run the
    /// layer again during the backward pass (`--checkpoint-activations`).
    pub checkpoint_activations: bool,
}

impl Memory {
    /// Whether a pass in `mode` runs its layers checkpointed: only a pass
    /// that records a tape has activations to drop.
    pub(super) fn checkpoints(&self, mode: Mode) -> bool {
        self.checkpoint_activations && mode.pass == super::Pass::Differentiable
    }

    /// These settings for `model`, whose layers carry `streams` beside the
    /// hidden state, and which runs an attention that forms `whole` score
    /// matrices, when either names one: refused when they tile attention
    /// over such an attention (`tiles-unsupported`), or checkpoint
    /// activations, which keep only the hidden state, past such streams
    /// (`checkpoint-unsupported`).
    pub(super) fn admitted(
        &self,
        model: &str,
        streams: Option<&str>,
        whole: Option<&str>,
    ) -> wisent_errors::Fallible<()> {
        if let (Some(tiles), Some(attention)) = (self.tiles, whole) {
            let flags = tiles.flags();
            return Err(refuse(
                &TILES_UNSUPPORTED,
                &[
                    ("model", model),
                    ("attention", attention),
                    ("flags", &flags),
                ],
            ));
        }
        match streams {
            Some(streams) if self.checkpoint_activations => Err(refuse(
                &CHECKPOINT_UNSUPPORTED,
                &[("model", model), ("streams", streams)],
            )),
            _ => Ok(()),
        }
    }

    /// The flags these settings were asked with, as the operator wrote them.
    pub(super) fn flags(&self) -> String {
        let tiles = self.tiles.map(Tiles::flags);
        let checkpoint = self
            .checkpoint_activations
            .then(|| "--checkpoint-activations".to_owned());
        [tiles, checkpoint]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(" ")
    }
}

impl Tiles {
    /// The two flags that ask for these tiles, as the operator wrote them.
    fn flags(self) -> String {
        format!(
            "--attention-query-tile {} --attention-key-tile {}",
            self.queries, self.keys
        )
    }
}

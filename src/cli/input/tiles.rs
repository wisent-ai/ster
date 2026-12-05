//! The flags that compute every attention in tiles
//! (docs/guide/tuning/fine-tuning.md#long-contexts), taken by every command
//! that runs a decoder over a long context: the trainers, `ster generate`
//! and `ster serve`.

use std::num::NonZeroUsize;

use ster::{failures::request::unpaired, model::Tiles};

use super::InputCheck;

#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct TileArgs {
    /// Queries in one tile of tiled attention: every attention is computed
    /// in tiles of this many queries by --attention-key-tile keys, with an
    /// online softmax, and the whole score matrix is never formed. Leave
    /// both out to form it whole.
    #[arg(long, requires = "attention_key_tile")]
    #[data(default)]
    attention_query_tile: Option<NonZeroUsize>,
    /// Keys in one tile of tiled attention; given with
    /// --attention-query-tile.
    #[arg(long, requires = "attention_query_tile")]
    #[data(default)]
    attention_key_tile: Option<NonZeroUsize>,
}

impl InputCheck for TileArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        match (self.attention_query_tile, self.attention_key_tile) {
            (Some(queries), None) => Err(unpaired(
                "tune",
                "attentionQueryTile",
                &queries.to_string(),
                "attentionKeyTile",
            )),
            (None, Some(keys)) => Err(unpaired(
                "tune",
                "attentionKeyTile",
                &keys.to_string(),
                "attentionQueryTile",
            )),
            _ => Ok(()),
        }
    }
}

impl TileArgs {
    /// The tiles these flags name, `None` when neither is given.
    pub(crate) fn tiles(&self) -> Option<Tiles> {
        self.attention_query_tile
            .zip(self.attention_key_tile)
            .map(|(queries, keys)| Tiles { queries, keys })
    }
}

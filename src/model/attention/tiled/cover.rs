//! Which keys of one tile a query tile may see: whether the tile's mask
//! hides it whole (skipped), shows it whole (no mask built) or cuts it (the
//! tile's mask, built from the rule rather than read from a whole one).

use candle_core::{Device, Tensor};

use super::super::super::cache::hidden_key;
use super::super::attend::padded_hidden;
use super::Visibility;
use super::kernel::Plan;

/// How much of one tile its mask hides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Cover {
    /// Every key of the tile is visible to every query: no mask is built.
    Visible,
    /// Some keys are hidden from some queries: the tile's mask is built.
    Partial,
    /// No query sees any key: the tile adds nothing and is skipped.
    Hidden,
}

/// The cover of two parts of one tile together.
fn joined(first: Cover, second: Cover) -> Cover {
    match (first, second) {
        (Cover::Hidden, Cover::Hidden) => Cover::Hidden,
        (Cover::Visible, Cover::Visible) => Cover::Visible,
        _ => Cover::Partial,
    }
}

/// The cover [`hidden_key`] gives the queries `first_query..=last_query`
/// over the keys `start..=last_key`, all at absolute positions, read from
/// the tile's extreme pairs: hidden whole when even its nearest pair is
/// hidden, visible whole when even its farthest pair is visible.
fn causal(
    first_query: usize,
    last_query: usize,
    start: usize,
    last_key: usize,
    window: Option<usize>,
    chunk_lookback: Option<usize>,
) -> Cover {
    let (hidden, visible) = match (window, chunk_lookback) {
        (Some(size), Some(lookback)) if size > 0 => (
            last_key / size + lookback < first_query / size,
            start / size + lookback >= last_query / size,
        ),
        (Some(window), None) => (
            first_query >= last_key + window,
            last_query < start + window,
        ),
        _ => (false, true),
    };
    if start > last_query || hidden {
        Cover::Hidden
    } else if last_key <= first_query && visible {
        Cover::Visible
    } else {
        Cover::Partial
    }
}

/// The cover of a padded row's filler queries over the keys
/// `start..=last_key`: they see every key below the row's `length`.
fn filler(start: usize, last_key: usize, length: usize) -> Cover {
    if start >= length {
        Cover::Hidden
    } else if last_key < length {
        Cover::Visible
    } else {
        Cover::Partial
    }
}

impl Plan {
    /// How much of the tile of queries `first..first + count` over keys
    /// `start..start + width` the mask hides.
    ///
    /// In a padded batch a row's real queries (below its length) follow the
    /// causal rule, its filler queries see every real key and nothing past
    /// it; the tile's cover is every row's, and a tile of keys past every
    /// row's length is hidden whole.
    pub fn cover(&self, first: usize, count: usize, start: usize, width: usize) -> Cover {
        let first_query = self.scores.index_pos + first;
        let last_query = first_query + count - 1;
        let last_key = start + width - 1;
        let (lengths, window, chunk_lookback) = match &self.scores.visibility {
            Visibility::All => return Cover::Visible,
            Visibility::Dense(_) => return Cover::Partial,
            Visibility::Causal {
                window,
                chunk_lookback,
            } => (None, *window, *chunk_lookback),
            Visibility::Padded {
                lengths,
                window,
                chunk_lookback,
            } => (Some(lengths), *window, *chunk_lookback),
        };
        let rule = |last: usize| causal(first_query, last, start, last_key, window, chunk_lookback);
        let Some(lengths) = lengths else {
            return rule(last_query);
        };
        let parts = lengths.iter().flat_map(|&length| {
            let real = (first_query < length).then(|| rule(last_query.min(length - 1)));
            let fill = (last_query >= length).then(|| filler(start, last_key, length));
            real.into_iter().chain(fill)
        });
        // fallback: a batch of no rows has no query to see a key; the
        // decoder refuses one before any pass, so this is never reached.
        parts.reduce(joined).unwrap_or(Cover::Hidden)
    }

    /// The mask of a tile its rule cuts, `1` where a key is hidden:
    /// `[queries, keys]` for one sequence, `[batch, 1, queries, keys]` for a
    /// padded batch, or the caller's mask cut to the tile.
    pub fn hidden_tile(
        &self,
        first: usize,
        count: usize,
        start: usize,
        width: usize,
        device: &Device,
    ) -> candle_core::Result<Option<Tensor>> {
        let queries = self.scores.index_pos + first..self.scores.index_pos + first + count;
        let keys = start..start + width;
        Ok(Some(match &self.scores.visibility {
            Visibility::All => return Ok(None),
            Visibility::Dense(mask) => {
                let rank = mask.rank();
                let mask = match mask.dim(rank - 2)? {
                    1 => mask.clone(),
                    _ => mask.narrow(rank - 2, first, count)?,
                };
                match mask.dim(rank - 1)? {
                    1 => mask,
                    _ => mask.narrow(rank - 1, start, width)?,
                }
            }
            Visibility::Causal {
                window,
                chunk_lookback,
            } => {
                let (window, lookback) = (*window, *chunk_lookback);
                let hidden: Vec<u8> = queries
                    .flat_map(|query| {
                        keys.clone()
                            .map(move |key| u8::from(hidden_key(query, key, window, lookback)))
                    })
                    .collect();
                Tensor::from_vec(hidden, (count, width), device)?
            }
            Visibility::Padded {
                lengths,
                window,
                chunk_lookback,
            } => {
                let (window, lookback) = (*window, *chunk_lookback);
                let hidden: Vec<u8> = lengths
                    .iter()
                    .flat_map(|&length| {
                        let keys = keys.clone();
                        queries.clone().flat_map(move |query| {
                            keys.clone().map(move |key| {
                                u8::from(padded_hidden(query, key, length, window, lookback))
                            })
                        })
                    })
                    .collect();
                Tensor::from_vec(hidden, (lengths.len(), 1, count, width), device)?
            }
        }))
    }
}

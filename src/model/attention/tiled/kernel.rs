//! One tiled attention's plan: its tiles, the scores of one query tile over
//! one key tile, which tiles a mask hides whole, and the forward pass.
//!
//! Grouped queries share their key-value head without repeating it: the
//! `repeats` query heads of one group, laid out next to each other, are read
//! as one `[batch, key_value_heads, repeats · queries, width]` block against
//! that head's keys, a view of the same storage, and the scores are read
//! back per query head for the bias, the mask and the softmax.

use candle_core::{D, DType, Tensor};

use super::super::super::memory::Tiles;
use super::super::attend::masked_fill;
use super::Scores;
use super::cover::Cover;

/// One key tile: its index among the key tiles, where it starts, how many
/// keys it holds, and how much of it the mask hides from the query tile.
pub(super) type KeyTile = (usize, usize, usize, Cover);

#[derive(Debug, Clone)]
pub(super) struct Plan {
    pub scores: Scores,
    pub tiles: Tiles,
    pub batch: usize,
    pub heads: usize,
    pub key_value_heads: usize,
    pub sequence: usize,
    pub keys: usize,
    pub value_dim: usize,
}

/// `(start, length)` of each tile of `width` over `total` positions.
pub(super) fn spans(total: usize, width: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..total)
        .step_by(width)
        .map(move |start| (start, width.min(total - start)))
}

impl Plan {
    pub fn new(
        scores: Scores,
        tiles: Tiles,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
    ) -> candle_core::Result<Self> {
        let (batch, heads, sequence, _) = query.dims4()?;
        let (_, key_value_heads, keys, _) = key.dims4()?;
        let (_, _, _, value_dim) = value.dims4()?;
        Ok(Self {
            scores,
            tiles,
            batch,
            heads,
            key_value_heads,
            sequence,
            keys,
            value_dim,
        })
    }

    pub fn query_spans(&self) -> impl Iterator<Item = (usize, usize)> {
        spans(self.sequence, self.tiles.queries.get())
    }

    pub fn key_spans(&self) -> impl Iterator<Item = (usize, usize)> {
        spans(self.keys, self.tiles.keys.get())
    }

    /// The key tiles the query tile `(first, count)` sees any of.
    pub fn key_tiles(&self, first: usize, count: usize) -> impl Iterator<Item = KeyTile> + '_ {
        self.key_spans()
            .enumerate()
            .map(move |(slot, (start, width))| {
                (slot, start, width, self.cover(first, count, start, width))
            })
            .filter(|&(_, _, _, cover)| cover != Cover::Hidden)
    }

    /// The keys and values of the tile at `start`, `width` long, one per
    /// key-value head.
    pub fn key_value_tile(
        &self,
        key: &Tensor,
        value: &Tensor,
        start: usize,
        width: usize,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let tile = |input: &Tensor| input.narrow(2, start, width)?.contiguous();
        Ok((tile(key)?, tile(value)?))
    }

    /// `input` `[batch, heads, rows, width]` read as `[batch,
    /// key_value_heads, repeats · rows, width]`: each group's query heads one
    /// block against its key-value head.
    pub fn grouped(&self, input: &Tensor) -> candle_core::Result<Tensor> {
        let (batch, heads, rows, width) = input.dims4()?;
        let grouped_rows = heads / self.key_value_heads * rows;
        input.reshape((batch, self.key_value_heads, grouped_rows, width))
    }

    /// `input` `[batch, key_value_heads, repeats · rows, width]` read back as
    /// `[batch, heads, rows, width]`.
    pub fn headed(&self, input: &Tensor, rows: usize) -> candle_core::Result<Tensor> {
        let (batch, _, _, width) = input.dims4()?;
        input.reshape((batch, self.heads, rows, width))
    }

    /// The scores of the query tile at `first`, `[batch, heads, queries,
    /// head_dim]`, over the key tile `tile`, `[batch, key_value_heads, keys,
    /// head_dim]`, as `[batch, heads, queries, keys]`: before the softcap
    /// (with the bias), and after the softcap and the mask.
    pub fn scores_tile(
        &self,
        query: &Tensor,
        key: &Tensor,
        first: usize,
        tile: KeyTile,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let (_, start, width, cover) = tile;
        let (_, _, count, _) = query.dims4()?;
        let device = query.device();
        let products = self.grouped(query)?.matmul(&key.t()?)?;
        let raw = (self.headed(&products, count)? / self.scores.divisor)?;
        let raw = match &self.scores.alibi {
            // Measured from each query's absolute position, the last key at
            // the last query's (see `Attention::attend`).
            Some(alibi) if alibi.root => {
                let first_key = (self.scores.index_pos + self.sequence) as f64 - self.keys as f64;
                let queries = (Tensor::arange(first as u32, (first + count) as u32, device)?
                    .to_dtype(DType::F32)?
                    + self.scores.index_pos as f64)?
                    .unsqueeze(D::Minus1)?;
                let keys = (Tensor::arange(start as u32, (start + width) as u32, device)?
                    .to_dtype(DType::F32)?
                    + first_key)?;
                let distance = queries.broadcast_sub(&keys)?.relu()?.sqrt()?;
                raw.broadcast_sub(&alibi.slopes.broadcast_mul(&distance)?)?
            }
            Some(alibi) => {
                let keys = Tensor::arange(start as u32, (start + width) as u32, device)?
                    .to_dtype(DType::F32)?;
                raw.broadcast_add(&alibi.slopes.broadcast_mul(&keys)?)?
            }
            None => raw,
        };
        let capped = match self.scores.softcap {
            Some(cap) => ((&raw / cap)?.tanh()? * cap)?,
            None => raw.clone(),
        };
        let hidden = match cover {
            Cover::Visible => None,
            _ => self.hidden_tile(first, count, start, width, device)?,
        };
        let Some(hidden) = hidden else {
            return Ok((raw, capped));
        };
        let hidden = hidden.broadcast_as(capped.shape())?;
        let masked = masked_fill(&capped, &hidden, f32::NEG_INFINITY)?;
        Ok((raw, masked))
    }

    /// The attention over every tile and the log-sum-exp of each query's
    /// scores, `[batch, heads, sequence, value_dim]` and `[batch, heads,
    /// sequence, 1]`, recording no tape when the inputs record none.
    pub fn forward(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let device = query.device();
        let mut outputs = Vec::new();
        let mut logsumexps = Vec::new();
        for (first, count) in self.query_spans() {
            let query_tile = query.narrow(2, first, count)?.contiguous()?;
            let rows = (self.batch, self.heads, count, 1);
            // A sink is a logit every query's softmax starts with, its
            // exponential the first term of the sum and no value read.
            let (mut max, mut total) = match &self.scores.sinks {
                Some(sinks) => (
                    sinks.broadcast_as(rows)?.contiguous()?,
                    Tensor::ones(rows, DType::F32, device)?,
                ),
                None => (
                    Tensor::full(f32::NEG_INFINITY, rows, device)?,
                    Tensor::zeros(rows, DType::F32, device)?,
                ),
            };
            let mut weighted = Tensor::zeros(
                (self.batch, self.heads, count, self.value_dim),
                DType::F32,
                device,
            )?;
            for tile in self.key_tiles(first, count) {
                let (key_tile, value_tile) = self.key_value_tile(key, value, tile.1, tile.2)?;
                let (_, scores) = self.scores_tile(&query_tile, &key_tile, first, tile)?;
                let next = max.maximum(&scores.max_keepdim(D::Minus1)?)?;
                // fallback: a row every key so far hid has a maximum of
                // negative infinity; the lowest finite value stands in as its
                // shift, which keeps its exponentials zero, not not-a-number.
                let shift = next.maximum(f32::MIN)?;
                let weights = scores.broadcast_sub(&shift)?.exp()?;
                let rescale = (&max - &shift)?.exp()?;
                total = ((total * &rescale)? + weights.sum_keepdim(D::Minus1)?)?;
                let read = self.grouped(&weights)?.matmul(&value_tile)?;
                let read = self.headed(&read, count)?;
                weighted = (weighted.broadcast_mul(&rescale)? + read)?;
                max = next;
            }
            outputs.push(weighted.broadcast_div(&total)?);
            // fallback: the same lowest finite value stands in for the
            // maximum of a row no key was visible to.
            logsumexps.push((max.maximum(f32::MIN)? + total.log()?)?);
        }
        Ok((Tensor::cat(&outputs, 2)?, Tensor::cat(&logsumexps, 2)?))
    }
}

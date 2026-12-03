//! The batched forward passes: right-padded rows of unequal length, and rows
//! that each pack several sequences end to end.

use super::*;

impl SteeringLlama {
    /// A batch of unequal-length sequences in a single pass.
    ///
    /// `tokens` is `[batch, sequence]` and `lengths` says how many of each
    /// row's columns are real; everything past a row's length is filler the
    /// caller stacked to make the rectangle. The logits come back
    /// `[batch, sequence, vocab]` — a full rectangle, of which only the first
    /// `lengths[row]` rows of each slab mean anything.
    ///
    /// **Padding sits on the right**, and both consequences are load-bearing.
    /// The first is positional: with no key-value cache every column `j` is
    /// absolute position `j`, so right padding leaves every real token at the
    /// position it would have held alone, and the one shared rotation of
    /// positions `0..sequence` is correct for all rows at once. Left padding would
    /// shift each row's real tokens by its own pad count, which no scalar
    /// `index_pos` can express and which this decoder has no per-row position
    /// argument to carry. The second is what the caller must then do: a row's
    /// real logits are rows `0..lengths[row]` of its slab, so a loss slices
    /// each row from the front and stops at its own length rather than
    /// slicing a common window off the end. (Left padding is the right choice
    /// for batched *decoding*, where aligning every row's last real token at
    /// the final column is what lets one cached step serve the whole batch.
    /// This path has no cache and never decodes.)
    ///
    /// Refusals, rather than a plausible-looking loss over filler: a batch
    /// with no rows or no columns, a `lengths` that does not describe every
    /// row, a row claiming more tokens than the batch is wide, a row claiming
    /// none at all, a batch wider than the positions the model was built for, a readout of one
    /// last position, and a key-value cache.
    ///
    /// Activations are not captured here. Capture is defined as row zero's
    /// final column, which in a padded batch is filler, and a per-row capture
    /// is a different feature than the one the steering path asked for.
    pub fn forward_batch(
        &self,
        tokens: &Tensor,
        lengths: &[usize],
        cache: &mut Cache,
        steering: Option<&SteeringPlan>,
        mode: Mode,
    ) -> Result<ForwardOutput> {
        let (batch, sequence) = tokens.dims2()?;
        // Every caller is `Runtime::forward_rows`, which pads encoded rows
        // (each of at least one token) to the longest, never past the limit
        // its run clamped to `max_position_embeddings`, with no cache and a
        // readout of every position: each of these is a defect of a caller,
        // not of anything a run was given.
        let filled = batch > 0 && sequence > 0;
        assert!(
            filled,
            "a batched forward needs at least one row of at least one token"
        );
        assert_eq!(
            lengths.len(),
            batch,
            "a batched forward gets one length per row"
        );
        assert!(
            !cache.use_kv_cache,
            "a batched forward cannot share one key-value cache across rows"
        );
        assert!(
            sequence <= self.config.max_position_embeddings,
            "a batch {sequence} tokens wide exceeds the {} positions this model was built for",
            self.config.max_position_embeddings
        );
        assert!(
            !matches!(mode.readout, Readout::LastPosition),
            "a batched forward cannot read one last position, because every row ends somewhere else"
        );
        let fitted = lengths
            .iter()
            .all(|&length| length > 0 && length <= sequence);
        assert!(fitted, "every row of a batch holds tokens and fits its width");
        // Under tiles a batch builds no mask, `sequence²` bytes a row: each
        // attention reads its rows' lengths from the cache and masks them
        // tile by tile by the rule `padded_causal_mask` writes.
        if self.memory.tiles.is_some() {
            cache.lengths = Some(lengths.to_vec());
            let output = self.decode(tokens, 0, cache, steering, None, &[], None, mode);
            cache.lengths = None;
            return output.map_err(lifted);
        }
        let full = padded_causal_mask(lengths, sequence, None, None, tokens.device())?;
        let windowed = match self.architecture.sliding_window {
            Some(window) if self.architecture.sliding_layers != 0 => Some(padded_causal_mask(
                lengths,
                sequence,
                Some(window),
                self.architecture.chunk_lookback,
                tokens.device(),
            )?),
            _ => None,
        };
        let masks = BatchMasks { full, windowed };
        self.decode(tokens, 0, cache, steering, None, &[], Some(&masks), mode)
            .map_err(lifted)
    }

    /// Why a sequence packed beside others in one row would not read what
    /// it reads alone on this decoder: a learned position table counts from
    /// the row's start, a chunked layer's chunks are absolute, a recurrent
    /// mixer carries its state from one sequence into the next, and tiled
    /// attention builds no mask a packing could extend. `None` when every
    /// packed sequence reads what it reads alone.
    pub fn packing_unfit(&self) -> Option<&'static str> {
        let architecture = &self.architecture;
        if self.positions.is_some() {
            Some("its positions are a learned table, which counts from the start of the row")
        } else if architecture.chunk_lookback.is_some() {
            Some("its chunked attention layers cut the row into chunks from its start")
        } else if architecture.state_space.is_some()
            || architecture.delta_rule.is_some()
            || architecture.lightning.is_some()
            || architecture.short_convolution.is_some()
        {
            Some("its recurrent mixers carry their state from one sequence into the next")
        } else if self.memory.tiles.is_some() {
            Some("tiled attention builds no mask a packing could extend")
        } else {
            None
        }
    }

    /// [`SteeringLlama::forward_batch`] over rows that each pack several
    /// sequences end to end, `segments[row]` their lengths in order: each
    /// sequence attends only within itself ([`packed_causal_mask`]). Every
    /// caller is `Runtime::forward_train_packed`, which refuses a decoder
    /// [`SteeringLlama::packing_unfit`] names.
    pub fn forward_packed(
        &self,
        tokens: &Tensor,
        segments: &[Vec<usize>],
        cache: &mut Cache,
        mode: Mode,
    ) -> Result<ForwardOutput> {
        let (batch, sequence) = tokens.dims2()?;
        assert!(
            segments.len() == batch && self.packing_unfit().is_none() && !cache.use_kv_cache,
            "a packed forward reads one segment list per row of a decoder that packs, with no key-value cache"
        );
        let full = packed_causal_mask(segments, sequence, None, tokens.device())?;
        let windowed = match self.architecture.sliding_window {
            Some(window) if self.architecture.sliding_layers != 0 => {
                Some(packed_causal_mask(segments, sequence, Some(window), tokens.device())?)
            }
            _ => None,
        };
        let masks = BatchMasks { full, windowed };
        self.decode(tokens, 0, cache, None, None, &[], Some(&masks), mode).map_err(lifted)
    }
}

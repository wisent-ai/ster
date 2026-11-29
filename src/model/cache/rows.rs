//! A decode's rows: the state a decode of several sequences keeps for each
//! of them, picked out by row or joined across decodes that stand at one
//! position.
//!
//! Every per-sequence slot of a [`Cache`] holds its rows on the leading
//! axis — the attention layers' keys and values, the recurrent mixers'
//! histories and scans, Inkling's short convolutions, DeepSeek-V4's
//! compressors and the sparse indexers' keys — and LongCat's n-gram context
//! keeps one list per row, so a row is the same index in every slot. What
//! one call leaves for the layers after it within that same call
//! (`shared`, `index_mask`, `shortcut`, `token_ids`) is rewritten by the
//! next call before anything reads it, and starts empty here.
//!
//! Picking and joining copy values and never compute with them, so a row's
//! state after either is bit for bit the state it had.

use std::collections::HashMap;

use candle_core::{Result, Tensor};

use super::super::deepseek4::CompressorState;
use super::Cache;

/// A slot holding a pair of tensors, such as a layer's keys and values.
pub(in crate::model) type Pair = Option<(Tensor, Tensor)>;

impl Cache {
    /// This decode's state for `rows` only, in that order. A row named twice
    /// is copied, which is how one prompt's pass serves every completion
    /// drawn from it.
    pub fn select_rows(&self, rows: &[usize]) -> Result<Self> {
        let indices: Vec<u32> = rows.iter().map(|&row| row as u32).collect();
        let indices = Tensor::from_vec(indices, rows.len(), &self.device)?;
        let pick = |tensor: &Tensor| tensor.index_select(&indices, 0);
        let mut convolutions = HashMap::with_capacity(self.convolutions.len());
        for (key, history) in &self.convolutions {
            convolutions.insert(*key, pick(history)?);
        }
        let mut compressors = HashMap::with_capacity(self.compressors.len());
        for (key, state) in &self.compressors {
            compressors.insert(*key, state.select_rows(&indices)?);
        }
        Ok(Self {
            kvs: select_pairs(&self.kvs, &indices)?,
            states: select_pairs(&self.states, &indices)?,
            convolutions,
            compressors,
            index_keys: self
                .index_keys
                .iter()
                .map(|slot| slot.as_ref().map(pick).transpose())
                .collect::<Result<_>>()?,
            ngram_context: self
                .ngram_context
                .as_ref()
                .map(|kept| rows.iter().map(|&row| kept[row].clone()).collect()),
            ..self.emptied()
        })
    }

    /// The decodes in `parts` as one, their rows in order. Every part is a
    /// decode of the same model standing at the same position, so each holds
    /// the same slots at the same widths and differs only in its rows.
    pub fn join_rows(parts: &[Self]) -> Result<Self> {
        let (first, _) = parts
            .split_first()
            .expect("a join names at least one decode");
        let mut convolutions = HashMap::with_capacity(first.convolutions.len());
        for key in first.convolutions.keys() {
            let held: Vec<&Tensor> = parts
                .iter()
                .map(|part| &part.convolutions[key])
                .collect();
            convolutions.insert(*key, Tensor::cat(&held, 0)?);
        }
        let mut compressors = HashMap::with_capacity(first.compressors.len());
        for key in first.compressors.keys() {
            let held: Vec<&CompressorState> = parts
                .iter()
                .map(|part| &part.compressors[key])
                .collect();
            compressors.insert(*key, CompressorState::join_rows(&held)?);
        }
        // LongCat keeps a context only once a decode has run a call; parts
        // at one position have all run one or none.
        let ngram_context = parts
            .iter()
            .map(|part| part.ngram_context.clone())
            .collect::<Option<Vec<Vec<Vec<u32>>>>>()
            .map(|kept| kept.into_iter().flatten().collect());
        Ok(Self {
            kvs: join_slots(parts, |part| &part.kvs)?,
            states: join_slots(parts, |part| &part.states)?,
            convolutions,
            compressors,
            index_keys: (0..first.index_keys.len())
                .map(|layer| {
                    let held: Vec<&Tensor> = parts
                        .iter()
                        .filter_map(|part| part.index_keys[layer].as_ref())
                        .collect();
                    joined(&held, parts.len(), "indexer keys")
                })
                .collect::<Result<_>>()?,
            ngram_context,
            ..first.emptied()
        })
    }

    /// Every layer's cached keys and values, `[batch, heads, keys, width]`,
    /// taken out and the slots left empty: what a paged decode writes into
    /// its blocks after a pass, keeping only the rest of the state here.
    pub fn take_keys_values(&mut self) -> Vec<Option<(Tensor, Tensor)>> {
        let layers = self.kvs.len();
        std::mem::replace(&mut self.kvs, vec![None; layers])
    }

    /// `kvs` as every layer's cached keys and values, as a paged decode
    /// gathers them from its blocks before a pass: one slot per layer.
    pub fn put_keys_values(&mut self, kvs: Vec<Option<(Tensor, Tensor)>>) {
        // Every caller hands back slots it took from a cache of this model.
        assert_eq!(kvs.len(), self.kvs.len(), "a decode's keys and values hold one slot per layer");
        self.kvs = kvs;
    }

    /// Whether every state a pass left here besides the keys and values is
    /// empty: no recurrent scan, convolution history, compressor, indexer
    /// key or n-gram context. Only then is a prompt's state at any of its
    /// positions rebuilt from its keys and values alone, which is what a
    /// pass that starts from another prompt's leading blocks needs.
    pub fn holds_only_keys_values(&self) -> bool {
        self.states.iter().all(Option::is_none)
            && self.convolutions.is_empty()
            && self.compressors.is_empty()
            && self.index_keys.iter().all(Option::is_none)
            && self.ngram_context.is_none()
    }

    /// This cache's fixed parts — its rotations, masks and settings — with
    /// every per-row and per-call slot empty.
    fn emptied(&self) -> Self {
        let layers = self.kvs.len();
        Self {
            masks: self.masks.clone(),
            use_kv_cache: self.use_kv_cache,
            kvs: vec![None; layers],
            states: vec![None; layers],
            convolutions: HashMap::new(),
            compressors: HashMap::new(),
            token_ids: None,
            shared: vec![None; self.shared.len()],
            index_keys: vec![None; self.index_keys.len()],
            index_mask: None,
            shortcut: None,
            ngram_context: None,
            // Image features fill the one pass that reads the image tokens,
            // which comes before any decode is split or joined by row.
            images: None,
            chunk_lookback: self.chunk_lookback,
            tiles: self.tiles,
            lengths: None,
            heads: None,
            global: self.global.clone(),
            local: self.local.clone(),
            long: self.long.clone(),
            weights: self.weights,
            device: self.device.clone(),
        }
    }
}

/// Every pair in `slots` with only the rows `indices` names.
pub(in crate::model) fn select_pairs(slots: &[Pair], indices: &Tensor) -> Result<Vec<Pair>> {
    slots.iter().map(|slot| select_pair(slot, indices)).collect()
}

/// `slot` with only the rows `indices` names.
pub(in crate::model) fn select_pair(slot: &Pair, indices: &Tensor) -> Result<Pair> {
    slot.as_ref()
        .map(|(first, second)| -> Result<(Tensor, Tensor)> {
            Ok((first.index_select(indices, 0)?, second.index_select(indices, 0)?))
        })
        .transpose()
}

/// The pair slots `field` reads of every part, layer by layer, joined.
fn join_slots(parts: &[Cache], field: impl Fn(&Cache) -> &Vec<Pair>) -> Result<Vec<Pair>> {
    // fallback: no parts hold no layers to join.
    let layers = parts.first().map(|part| field(part).len()).unwrap_or_default();
    (0..layers)
        .map(|layer| {
            let held: Vec<&Pair> = parts.iter().map(|part| &field(part)[layer]).collect();
            join_pair(&held, "a layer's keys and values or recurrent state")
        })
        .collect()
}

/// The pairs `held` joined along their rows: empty when every part's slot
/// is, each half joined otherwise.
pub(in crate::model) fn join_pair(held: &[&Pair], slot: &str) -> Result<Pair> {
    let present: Vec<&(Tensor, Tensor)> = held.iter().filter_map(|pair| pair.as_ref()).collect();
    let firsts: Vec<&Tensor> = present.iter().map(|(first, _)| first).collect();
    let seconds: Vec<&Tensor> = present.iter().map(|(_, second)| second).collect();
    Ok(joined(&firsts, held.len(), slot)?.zip(joined(&seconds, held.len(), slot)?))
}

/// `present`, the tensors `parts` decodes held in one slot, joined along
/// their rows; `None` when none held it.
pub(in crate::model) fn joined(present: &[&Tensor], parts: usize, slot: &str) -> Result<Option<Tensor>> {
    if present.is_empty() {
        return Ok(None);
    }
    // Decodes of one model at one position have run the same layers over
    // the same number of tokens, so a slot one of them filled every one
    // filled: a join that finds otherwise was handed decodes at different
    // positions, which is a defect of its caller.
    assert_eq!(
        present.len(),
        parts,
        "every decode joined at one position holds {slot}"
    );
    Ok(Some(Tensor::cat(present, 0)?))
}

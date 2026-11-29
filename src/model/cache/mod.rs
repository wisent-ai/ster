//! What a decode carries between steps: the rotary frequencies, the causal
//! masks it has already built, and the keys and values of the tokens behind
//! it.

use std::collections::{BTreeMap, HashMap};

use candle_core::Result;
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::llama::Config;

use super::RopeScaling;

mod masks;
mod rotary;
mod rows;

pub(in crate::model) use rotary::{RotaryTable, base_frequencies, yarn_frequencies};
pub(in crate::model) use rows::{join_pair, joined, select_pair};
use rotary::rotary_frequencies;

/// One read's attention-head outputs: the layers asked for, and per layer
/// kept, the last position's output before the output projection,
/// `[heads, head width]` in F32, with the projection's weight `[hidden,
/// heads · head width]` in F32.
#[derive(Debug, Clone, Default)]
pub struct HeadCapture {
    pub layers: Vec<usize>,
    pub outputs: BTreeMap<usize, (Tensor, Tensor)>,
}

#[derive(Debug, Clone)]
pub struct Cache {
    masks: HashMap<(usize, usize, Option<usize>), Tensor>,
    pub(super) use_kv_cache: bool,
    /// Each attention layer's cached keys and values.
    pub(super) kvs: Vec<Option<(Tensor, Tensor)>>,
    /// Each recurrent mixer's decode state: its convolution history and its
    /// scan (Mamba, Mamba-2, LFM2's convolution). Kept apart from `kvs` so a
    /// layer that runs attention and a scan side by side (Falcon-H1) keeps
    /// both.
    pub(super) states: Vec<Option<(Tensor, Tensor)>>,
    /// Inkling's residual short convolutions' last `kernel - 1` inputs,
    /// `[batch, kernel - 1, channels]` in F32, under (layer, slot): a layer
    /// runs four of them.
    pub(super) convolutions: HashMap<(usize, usize), Tensor>,
    /// DeepSeek-V4's compressors' running state under (layer, slot): slot
    /// 0 the attention's compressor, slot 1 its indexer's.
    pub(super) compressors: HashMap<(usize, usize), super::deepseek4::CompressorState>,
    /// The ids of the tokens this call runs, which DeepSeek-V4's hash layers
    /// route by.
    pub(super) token_ids: Option<Vec<u32>>,
    /// The keys and values of the current call that Gemma 4's
    /// key-value-sharing layers reuse, under the layer that produced them.
    /// Rewritten on every call, whether or not `kvs` keeps a history.
    pub(super) shared: Vec<Option<(Tensor, Tensor)>>,
    /// DeepSeek Sparse Attention's indexer keys per layer, `[batch, 1,
    /// keys, index_head_dim]` in F32, history included when the cache keeps
    /// one.
    pub(super) index_keys: Vec<Option<Tensor>>,
    /// The keys the last indexed layer of this call hid, which GLM-5's
    /// `shared` layers reuse.
    pub(super) index_mask: Option<Tensor>,
    /// LongCat-Flash's shortcut experts' output for the stored layer this
    /// call is in, set by its first half and taken by its second.
    pub(super) shortcut: Option<Tensor>,
    /// The last `emb_neighbor_num - 1` tokens of every sequence, which
    /// LongCat's n-gram embeddings hash the next call's tokens with.
    pub(super) ngram_context: Option<Vec<Vec<u32>>>,
    /// The image features the next pass splices in at its image tokens,
    /// taken by that pass (docs/guide/models/vision.md).
    pub(super) images: Option<super::Images>,
    /// How many earlier chunks a windowed layer's query also sees when the
    /// model attends by chunks (Llama 4, Rnj-1); `None` for sliding
    /// windows.
    pub(super) chunk_lookback: Option<usize>,
    /// The tiles every grouped-query attention of a pass is computed in,
    /// which the decoder sets from its [`Memory`](super::Memory) at the
    /// start of each pass; `None` forms each attention's whole score matrix.
    pub(super) tiles: Option<super::Tiles>,
    /// The real length of each row of the padded batch this pass runs, set
    /// only for the pass of a batch tiled attention masks by rule
    /// ([`SteeringLlama::forward_batch`](super::SteeringLlama::forward_batch)).
    pub(super) lengths: Option<Vec<usize>>,
    /// The attention heads' outputs a read asked for: the layers to keep,
    /// and, once the pass ran, each one's last-position output before the
    /// output projection with that projection's weight
    /// (`ster vector iti`). `None` keeps nothing.
    pub(super) heads: Option<HeadCapture>,
    /// The global rotation, held in F32 whatever the weights are. See
    /// [`Cache::new`].
    pub(super) global: RotaryTable,
    /// The rotation sliding-window layers use, when the family gives them
    /// their own base (Gemma 3's `rope_local_base_freq`).
    pub(super) local: Option<RotaryTable>,
    /// LongRoPE's rotation for a sequence that runs past the original
    /// context, and that context's length.
    pub(super) long: Option<(RotaryTable, usize)>,
    /// The dtype the base weights were mapped at. [`apply_rotary`] casts each
    /// rotated query and key back to it, so a half-precision checkpoint keeps
    /// a half-precision key-value cache and residual stream.
    pub(super) weights: DType,
    pub(super) device: Device,
}

impl Cache {
    /// `dtype` is the dtype the base weights were mapped at, and it is
    /// deliberately *not* the dtype of the rotation. Position angles are
    /// computed in F32 whatever the weights are: in F16 the mantissa runs out
    /// long before `max_position_embeddings` does — two neighbouring
    /// positions late in the context round to the same angle, which rotates
    /// two different tokens identically and is invisible in the loss.
    /// [`apply_rotary`] casts each query and key back to the weights' dtype
    /// afterwards so the key-value cache still stores half-precision keys.
    ///
    /// Each rotation keeps only its `rotary_dim / 2` frequencies; the angles
    /// of the positions one call rotates are computed for that call, so the
    /// cache does not grow with `max_position_embeddings` (ten million for
    /// MiniMax-Text-01).
    ///
    /// The architecture supplies the width the global rotation spans
    /// (`rotary_dim`, which a config may set apart from the head width, or
    /// Gemma 4's full-attention head width), the scaling on the global
    /// rotation, and a second base for sliding-window layers when the family
    /// has one, over `rotary_dim`.
    pub fn new(
        use_kv_cache: bool,
        dtype: DType,
        config: &Config,
        architecture: &super::Architecture,
        device: &Device,
    ) -> Result<Self> {
        let rotary_dim = architecture.global_rotary_dim();
        let global = rotary_frequencies(config, rotary_dim, config.rope_theta);
        let (global, long) = match &architecture.rope_scaling {
            RopeScaling::None => (RotaryTable::new(global, 1.0, device)?, None),
            RopeScaling::Linear(factor) => (
                RotaryTable::new(
                    global
                        .into_iter()
                        .map(|frequency| frequency / factor)
                        .collect(),
                    1.0,
                    device,
                )?,
                None,
            ),
            RopeScaling::LongRope {
                short,
                long,
                original,
                short_attention,
                long_attention,
            } => {
                let rescaled = |factors: &[f32]| -> Vec<f32> {
                    global
                        .iter()
                        .zip(factors)
                        .map(|(frequency, factor)| frequency / factor)
                        .collect()
                };
                let short = RotaryTable::new(rescaled(short), *short_attention, device)?;
                let long = RotaryTable::new(rescaled(long), *long_attention, device)?;
                (short, Some((long, *original)))
            }
            RopeScaling::Yarn {
                factor,
                original,
                beta_fast,
                beta_slow,
                attention,
                truncate,
            } => (
                RotaryTable::new(
                    yarn_frequencies(
                        &global,
                        rotary_dim,
                        config.rope_theta,
                        *factor,
                        *original,
                        (*beta_fast, *beta_slow),
                        *truncate,
                    ),
                    *attention,
                    device,
                )?,
                None,
            ),
            RopeScaling::Proportional { rotated, factor } => (
                RotaryTable::new(
                    global
                        .into_iter()
                        .enumerate()
                        .map(|(pair, frequency)| {
                            if pair < *rotated {
                                frequency / factor
                            } else {
                                0.0
                            }
                        })
                        .collect(),
                    1.0,
                    device,
                )?,
                None,
            ),
        };
        let local = match architecture.local_rope_theta {
            Some(theta) => Some(RotaryTable::new(
                base_frequencies(architecture.rotary_dim, theta),
                1.0,
                device,
            )?),
            None => None,
        };
        Ok(Self {
            masks: HashMap::new(),
            use_kv_cache,
            kvs: vec![None; config.num_hidden_layers],
            states: vec![None; config.num_hidden_layers],
            convolutions: HashMap::new(),
            compressors: HashMap::new(),
            token_ids: None,
            shared: vec![None; config.num_hidden_layers],
            index_keys: vec![None; config.num_hidden_layers],
            index_mask: None,
            shortcut: None,
            ngram_context: None,
            images: None,
            chunk_lookback: architecture.chunk_lookback,
            tiles: None,
            lengths: None,
            heads: None,
            global,
            local,
            long,
            weights: dtype,
            device: device.clone(),
        })
    }

    /// Hands `images` to the next pass through this cache, which splices
    /// them in at its image tokens and drops them.
    pub fn set_images(&mut self, images: super::Images) {
        self.images = Some(images);
    }

    /// Asks the next pass to keep every attention head's last-position
    /// output at `layers`, read back by [`Cache::take_heads`].
    pub fn capture_heads(&mut self, layers: &[usize]) {
        self.heads = Some(HeadCapture {
            layers: layers.to_vec(),
            outputs: BTreeMap::new(),
        });
    }

    /// What the last pass kept of the heads [`Cache::capture_heads`] asked
    /// for, the capture ended.
    pub fn take_heads(&mut self) -> Option<HeadCapture> {
        self.heads.take()
    }
}

/// Whether `query` may not see `key`: it is in the query's future, or it is
/// `window` or more positions behind it — or, when the model attends by
/// chunks (`chunk_lookback`), `window` is the chunk size and `key` lies in
/// a chunk more than `chunk_lookback` chunks before the query's (Llama 4's
/// chunked attention looks back none, Rnj-1's one).
pub(super) fn hidden_key(
    query: usize,
    key: usize,
    window: Option<usize>,
    chunk_lookback: Option<usize>,
) -> bool {
    if key > query {
        return true;
    }
    match (window, chunk_lookback) {
        (Some(size), Some(lookback)) if size > 0 => key / size + lookback < query / size,
        (Some(window), None) => query - key >= window,
        _ => false,
    }
}

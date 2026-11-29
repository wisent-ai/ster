//! The key-value pool: a declared number of fixed-size blocks of token
//! slots, every layer's keys and values for a slot at one index, each block
//! counted by how many block tables hold it.
//!
//! A row's block table lists the blocks its positions fall in, in order:
//! position `p` is slot `p mod block_tokens` of block `table[p / block_tokens]`.
//! Rows admitted from one prompt start from the prompt's table and share
//! its blocks; the one block a row writes into while another still holds it
//! — the prompt's last, when the prompt does not fill it — is copied first
//! (copy on write), so a row never writes a slot another row reads.
//!
//! Blocks are promised before they are taken: a row is admitted only with
//! every block its longest continuation could need set aside, so a row
//! once running never waits for a block, and a request that cannot be
//! promised its blocks waits in line instead.

use wisent_errors::Fallible as Result;
use candle_core::{Device, Tensor};

use super::PoolSettings;

/// A block's index in the pool.
pub(super) type BlockId = usize;

/// The blocks a request spans with blocks of `block_tokens` slots: those
/// its `prompt` fills, which rows of one prompt share, and those the
/// continuation writes, `stored` keys in all — its own copy of a shared
/// last prompt block included.
pub(super) fn need(block_tokens: usize, prompt: usize, stored: usize) -> (usize, usize) {
    let prompt_blocks = prompt.div_ceil(block_tokens);
    let own = if stored > prompt {
        stored.div_ceil(block_tokens) - prompt / block_tokens
    } else {
        Default::default()
    };
    (prompt_blocks, own)
}

/// The pool that keeps each row's whole sequence in one block, for a
/// caller that declares none: blocks as long as the longest of `requests`
/// — each its prompt and the keys its longest continuation keeps — and as
/// many as the `rows` hungriest requests need when none shares its prompt.
pub(in crate::runtime::infer) fn whole_sequences(requests: &[(usize, usize)], rows: usize) -> PoolSettings {
    let block_tokens = requests
        .iter()
        .map(|&(prompt, stored)| prompt.max(stored))
        .max()
        // fallback: no requests need no block of tokens.
        .unwrap_or_default();
    let mut needs: Vec<usize> = requests
        .iter()
        .map(|&(prompt, stored)| {
            let (prompt_blocks, own) = need(block_tokens, prompt, stored);
            prompt_blocks + own
        })
        .collect();
    needs.sort_unstable_by(|left, right| right.cmp(left));
    PoolSettings {
        block_tokens,
        blocks: needs.iter().take(rows).sum(),
    }
}

pub(super) struct Pool {
    block_tokens: usize,
    blocks: usize,
    /// How many tables hold each block; a free block is held by none.
    holders: Vec<usize>,
    free: Vec<BlockId>,
    /// Blocks promised to admitted rows and not yet taken.
    reserved: usize,
    /// Each layer's keys and values, `[blocks · block_tokens, heads,
    /// width]`, made at the first write; `None` for a layer that caches
    /// none.
    layers: Vec<Option<(Tensor, Tensor)>>,
    device: Device,
}

impl Pool {
    pub(super) fn new(block_tokens: usize, blocks: usize, device: &Device) -> Self {
        Self {
            block_tokens,
            blocks,
            holders: vec![Default::default(); blocks],
            // Taken from the end, so block zero goes first.
            free: (0..blocks).rev().collect(),
            reserved: Default::default(),
            layers: Vec::new(),
            device: device.clone(),
        }
    }

    pub(super) fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    pub(super) fn blocks(&self) -> usize {
        self.blocks
    }

    pub(super) fn free(&self) -> usize {
        self.free.len()
    }

    pub(super) fn reserved(&self) -> usize {
        self.reserved
    }

    /// Free blocks nobody has been promised.
    pub(super) fn available(&self) -> usize {
        self.free.len() - self.reserved
    }

    /// A free block, held once. Every caller checked `available` first.
    pub(super) fn take(&mut self) -> BlockId {
        let block = self.free.pop().expect("a block is taken only after the pool was found to have one");
        self.holders[block] = 1;
        block
    }

    pub(super) fn reserve(&mut self, count: usize) {
        self.reserved += count;
    }

    pub(super) fn unreserve(&mut self, count: usize) {
        self.reserved -= count;
    }

    /// Every block of `table` held once more.
    pub(super) fn share(&mut self, table: &[BlockId]) {
        for &block in table {
            self.holders[block] += 1;
        }
    }

    /// Whether exactly one table holds `block`.
    pub(super) fn held_once(&self, block: BlockId) -> bool {
        self.holders[block] == 1
    }

    /// Every block of `table` held once less, and freed when nobody holds it.
    pub(super) fn release(&mut self, table: &[BlockId]) {
        for &block in table {
            self.holders[block] -= 1;
            if self.holders[block] == 0 {
                self.free.push(block);
            }
        }
    }

    /// The slot position `position` of a row with `table` is kept in.
    pub(super) fn slot(&self, table: &[BlockId], position: usize) -> usize {
        table[position / self.block_tokens] * self.block_tokens + position % self.block_tokens
    }

    /// Makes the slot of `position` writable for a row with `table` and
    /// `promised` blocks left: a block taken when the position opens one,
    /// a copy when another table holds the block it falls in.
    pub(super) fn prepare(&mut self, table: &mut Vec<BlockId>, promised: &mut usize, position: usize) -> Result<()> {
        let index = position / self.block_tokens;
        let shared = table.get(index).is_some_and(|&block| self.holders[block] > 1);
        if index < table.len() && !shared {
            return Ok(());
        }
        *promised = promised
            .checked_sub(1)
            .expect("a row is admitted with every block its longest continuation needs promised");
        self.reserved -= 1;
        let fresh = self.take();
        if index == table.len() {
            table.push(fresh);
            return Ok(());
        }
        let block = table[index];
        self.copy(block, fresh, position - index * self.block_tokens)?;
        self.release(&[block]);
        table[index] = fresh;
        Ok(())
    }

    /// The first `count` slots of block `from`, every layer's, into `to`.
    fn copy(&self, from: BlockId, to: BlockId, count: usize) -> Result<()> {
        for (keys, values) in self.layers.iter().flatten() {
            for store in [keys, values] {
                // A deep copy: a store cannot be set from a view of itself.
                let held = store.narrow(0, from * self.block_tokens, count)?.copy()?;
                store.slice_set(&held, 0, to * self.block_tokens)?;
            }
        }
        Ok(())
    }

    /// Writes a prompt's keys and values — every layer's `[1, heads,
    /// prompt, width]` — into the blocks of `table`, in order, past its
    /// first `shared` blocks, which another prompt wrote with these very
    /// keys and values.
    pub(super) fn write_prompt(
        &mut self,
        kvs: &[Option<(Tensor, Tensor)>],
        table: &[BlockId],
        shared: usize,
    ) -> Result<()> {
        self.allocate(kvs)?;
        for (slot, store) in kvs.iter().zip(&self.layers) {
            let (Some((keys, values)), Some((key_store, value_store))) = (slot, store) else {
                continue;
            };
            for (written, store) in [(keys, key_store), (values, value_store)] {
                let tokens = written.squeeze(0)?.transpose(0, 1)?.contiguous()?;
                let length = tokens.dim(0)?;
                for (index, &block) in table.iter().enumerate().skip(shared) {
                    let start = index * self.block_tokens;
                    let count = self.block_tokens.min(length - start);
                    store.slice_set(&tokens.narrow(0, start, count)?, 0, block * self.block_tokens)?;
                }
            }
        }
        Ok(())
    }

    /// Writes the keys and values one pass appended at `position` — every
    /// layer's `[rows, heads, position + 1, width]` — row `r`'s into slot
    /// `slots[r]`.
    pub(super) fn write_step(&mut self, kvs: &[Option<(Tensor, Tensor)>], slots: &[usize], position: usize) -> Result<()> {
        for (slot, store) in kvs.iter().zip(&self.layers) {
            let (Some((keys, values)), Some((key_store, value_store))) = (slot, store) else {
                continue;
            };
            for (written, store) in [(keys, key_store), (values, value_store)] {
                let appended = written.narrow(2, position, 1)?.squeeze(2)?.contiguous()?;
                for (row, &slot) in slots.iter().enumerate() {
                    store.slice_set(&appended.narrow(0, row, 1)?, 0, slot)?;
                }
            }
        }
        Ok(())
    }

    /// Every layer's keys and values at `slots` — `rows` rows of
    /// `positions` slots each, in order — as a cache holds them, `[rows,
    /// heads, positions, width]`.
    pub(super) fn gather(&self, slots: &Tensor, rows: usize, positions: usize) -> Result<Vec<Option<(Tensor, Tensor)>>> {
        let read = |store: &Tensor| -> Result<Tensor> {
            let (_, heads, width) = store.dims3()?;
            Ok(store
                .index_select(slots, 0)?
                .reshape((rows, positions, heads, width))?
                .transpose(1, 2)?
                .contiguous()?)
        };
        self.layers
            .iter()
            .map(|store| -> Result<Option<(Tensor, Tensor)>> {
                match store {
                    Some((keys, values)) => Ok(Some((read(keys)?, read(values)?))),
                    None => Ok(None),
                }
            })
            .collect()
    }

    /// The stores, made at the shapes and dtype of the first keys and
    /// values written: the whole declared pool, at once.
    fn allocate(&mut self, kvs: &[Option<(Tensor, Tensor)>]) -> Result<()> {
        if !self.layers.is_empty() {
            return Ok(());
        }
        let slots = self.blocks * self.block_tokens;
        let store = |like: &Tensor| -> Result<Tensor> {
            let (_, heads, _, width) = like.dims4()?;
            Ok(Tensor::zeros((slots, heads, width), like.dtype(), &self.device)?)
        };
        self.layers = kvs
            .iter()
            .map(|slot| -> Result<Option<(Tensor, Tensor)>> {
                match slot {
                    Some((keys, values)) => Ok(Some((store(keys)?, store(values)?))),
                    None => Ok(None),
                }
            })
            .collect::<Result<_>>()?;
        Ok(())
    }
}

//! The collectives a rank runs with the others of one group: the world, its
//! tensor-parallel ranks, or its data-parallel ranks. A group of one rank
//! runs none, and a group as large as the world runs over the world's ring;
//! the world's own NCCL communicator carries a collective on CUDA devices
//! when its group is the world.

use wisent_errors::Fallible as Result;
use candle_core::{DType, Tensor};

use super::mesh::Group;
use super::ring::Ring;
use super::{Link, World};

impl Link {
    /// The ring `group` exchanges over, given its size of `size` ranks in a
    /// world of `world`; `None` for a group of one rank.
    fn ring(&mut self, group: Group, size: usize, world: usize) -> Option<&mut Ring> {
        match group {
            _ if size == 1 => None,
            _ if size == world => Some(&mut self.world),
            Group::World => Some(&mut self.world),
            Group::Tensor => self.tensor.as_mut(),
            Group::Data => self.data.as_mut(),
        }
    }
}

impl World {
    /// How many ranks `group` holds around this rank.
    pub(crate) fn group_size(&self, group: Group) -> usize {
        self.mesh().size(group)
    }

    /// This rank's place in `group`.
    pub(crate) fn group_position(&self, group: Group) -> usize {
        let at = self.coordinates();
        match group {
            Group::World => self.rank(),
            Group::Tensor => at.tensor,
            Group::Data => at.data,
        }
    }

    /// The sum over `group` of the one-dimensional F32 `buffer`, the same
    /// bits on every rank of the group.
    pub(crate) fn all_reduce_sum(&self, buffer: Tensor, group: Group, phase: &str) -> Result<Tensor> {
        let (size, world) = (self.group_size(group), self.size());
        let Some(mut link) = self.link() else {
            return Ok(buffer);
        };
        #[cfg(feature = "nccl")]
        if size == world
            && let candle_core::Device::Cuda(device) = buffer.device()
        {
            let link = &mut *link;
            let nccl = super::ring::nccl::Nccl::opened(&mut link.nccl, &mut link.world, device, phase)?;
            nccl.all_reduce_sum(&buffer, &mut link.world, phase)?;
            return Ok(buffer);
        }
        let Some(ring) = link.ring(group, size, world) else {
            return Ok(buffer);
        };
        let mut values = buffer.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        ring.all_reduce_sum(&mut values, phase)?;
        let length = values.len();
        Ok(Tensor::from_vec(values, length, buffer.device())?)
    }

    /// The mean over `group` of the one-dimensional F32 `buffer`, the same
    /// bits on every rank of the group.
    pub(crate) fn all_reduce_mean(&self, buffer: Tensor, group: Group, phase: &str) -> Result<Tensor> {
        let size = self.group_size(group);
        if size == 1 {
            return Ok(buffer);
        }
        let summed = self.all_reduce_sum(buffer, group, phase)?;
        let divisor = Tensor::new(size as f32, summed.device())?;
        Ok(summed.broadcast_div(&divisor)?)
    }

    /// Every member of `group`'s one-dimensional F32 segment, in the group's
    /// order, where member `q` holds `counts[q]` values and this rank's are
    /// `own`.
    pub(crate) fn all_gather(&self, own: Tensor, counts: &[usize], group: Group, phase: &str) -> Result<Tensor> {
        let (size, world) = (self.group_size(group), self.size());
        let Some(mut link) = self.link() else {
            return Ok(own);
        };
        let Some(ring) = link.ring(group, size, world) else {
            return Ok(own);
        };
        let gathered = ring.all_gather(&own.to_dtype(DType::F32)?.to_vec1::<f32>()?, counts, phase)?;
        let length = gathered.len();
        Ok(Tensor::from_vec(gathered, length, own.device())?)
    }

    /// Every rank's `own` values on rank 0, in rank order, where rank `q`
    /// holds `counts[q]`; `None` on every other rank.
    pub(crate) fn gather(&self, own: Vec<f32>, counts: &[usize], phase: &str) -> Result<Option<Vec<Vec<f32>>>> {
        match self.link() {
            Some(mut link) => link.world.gather(&own, counts, phase),
            None => Ok(Some(vec![own])),
        }
    }

    /// Waits until every rank of `group` reaches this point.
    pub(crate) fn barrier(&self, group: Group, phase: &str) -> Result<()> {
        let (size, world) = (self.group_size(group), self.size());
        let Some(mut link) = self.link() else {
            return Ok(());
        };
        match link.ring(group, size, world) {
            Some(ring) => ring.barrier(phase),
            None => Ok(()),
        }
    }

    /// Rank 0's `text` on every rank; every other rank's own is not read.
    pub(crate) fn broadcast_text(&self, text: String, phase: &str) -> Result<String> {
        self.broadcast_text_in(Group::World, text, phase)
    }

    /// The `text` of `group`'s first member on every member of it; every
    /// other member's own is not read.
    pub(crate) fn broadcast_text_in(&self, group: Group, text: String, phase: &str) -> Result<String> {
        let (size, world) = (self.group_size(group), self.size());
        let Some(mut link) = self.link() else {
            return Ok(text);
        };
        let Some(ring) = link.ring(group, size, world) else {
            return Ok(text);
        };
        let mut length = (text.len() as u64).to_le_bytes();
        ring.broadcast(&mut length, phase)?;
        let mut bytes = text.into_bytes();
        bytes.resize(u64::from_le_bytes(length) as usize, u8::MIN);
        ring.broadcast(&mut bytes, phase)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

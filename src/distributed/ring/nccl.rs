//! The collectives of a run on CUDA devices, over NCCL, when Ster is built
//! with the `nccl` feature: the buffers never leave the device.
//!
//! The communicator is opened at the run's first collective on a CUDA
//! device, from the identifier rank 0 draws and the ring carries to every
//! other rank (NCCL's `ncclGetUniqueId` and `ncclCommInitRank`), on the
//! stream Candle computes on, so a collective is ordered after the kernels
//! that wrote its buffer. NCCL waits on a missing rank without a bound, so
//! every collective first meets the other ranks over the ring, whose waits
//! `--rank-timeout` bounds: a rank that stopped is named there, before NCCL
//! would wait on it. One communicator spans the world, so a run whose ranks
//! split their weights (`--tensor-parallel`) averages over the ring.

use std::ffi::c_char;
use std::mem::size_of;

use wisent_errors::Fallible as Result;
use candle_core::cuda_backend::cudarc::nccl::{Comm, Id, ReduceOp, result::NcclError, sys::ncclUniqueId};
use candle_core::{CpuStorage, CudaDevice, CudaStorage, InplaceOp1, Layout, Tensor};

use super::Ring;
use crate::failures::{refuse, tune::distributed::COLLECTIVE_FAILED};

/// One rank's NCCL communicator.
pub(in crate::distributed) struct Nccl {
    comm: Comm,
}

// SAFETY: an NCCL communicator may be used from any thread as long as no
// two threads use it at once (NCCL user guide, "Thread Safety"); `World`
// holds it behind the mutex that guards its ring, so one thread uses it at a
// time.
unsafe impl Send for Nccl {}

/// The refusal of `error` NCCL answered during `phase` on `rank` of `size`.
fn failed(phase: &str, rank: usize, size: usize, error: &str) -> wisent_errors::Fault {
    refuse(
        &COLLECTIVE_FAILED,
        &[
            ("phase", phase),
            ("rank", &rank.to_string()),
            ("world", &size.to_string()),
            ("error", error),
        ],
    )
}

impl Nccl {
    /// The communicator `slot` holds, opened over `ring` on `device` at the
    /// first collective.
    pub(in crate::distributed) fn opened<'a>(
        slot: &'a mut Option<Self>,
        ring: &mut Ring,
        device: &CudaDevice,
        phase: &str,
    ) -> Result<&'a mut Self> {
        let nccl = match slot.take() {
            Some(nccl) => nccl,
            None => Self::open(ring, device, phase)?,
        };
        Ok(slot.insert(nccl))
    }

    fn open(ring: &mut Ring, device: &CudaDevice, phase: &str) -> Result<Self> {
        let (rank, size) = (ring.rank(), ring.size());
        let nccl = |error: NcclError| failed(phase, rank, size, &format!("{error:?}"));
        let mut bytes = vec![u8::MIN; size_of::<ncclUniqueId>()];
        if rank == usize::default() {
            let id = Id::new().map_err(nccl)?;
            for (byte, held) in bytes.iter_mut().zip(id.internal()) {
                *byte = *held as u8;
            }
        }
        ring.broadcast(&mut bytes, phase)?;
        let id = Id::uninit(std::array::from_fn(|index| bytes[index] as c_char));
        let comm = Comm::from_rank(device.cuda_stream(), rank, size, id).map_err(nccl)?;
        Ok(Self { comm })
    }

    /// Sums the one-dimensional F32 `buffer` over every rank in place, once
    /// every rank has reached this collective.
    pub(in crate::distributed) fn all_reduce_sum(&self, buffer: &Tensor, ring: &mut Ring, phase: &str) -> Result<()> {
        ring.barrier(phase)?;
        buffer
            .inplace_op1(&AllReduce { comm: &self.comm })
            .map_err(|error| failed(phase, ring.rank(), ring.size(), &error.to_string()))
    }
}

/// NCCL's in-place sum of a contiguous F32 buffer.
struct AllReduce<'a> {
    comm: &'a Comm,
}

impl InplaceOp1 for AllReduce<'_> {
    fn name(&self) -> &'static str {
        "nccl-all-reduce-sum"
    }

    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> candle_core::Result<()> {
        Err(candle_core::Error::Msg("an NCCL all-reduce runs on a CUDA device".to_owned()))
    }

    fn cuda_fwd(&self, storage: &mut CudaStorage, layout: &Layout) -> candle_core::Result<()> {
        if !layout.is_contiguous() || layout.start_offset() != usize::default() {
            return Err(candle_core::Error::Msg(
                "an NCCL all-reduce takes a whole contiguous buffer".to_owned(),
            ));
        }
        let slice = storage.as_cuda_slice_mut::<f32>()?;
        self.comm
            .all_reduce_in_place(slice, &ReduceOp::Sum)
            .map(|_| ())
            .map_err(|error| candle_core::Error::Cuda(format!("{error:?}").into()))
    }
}

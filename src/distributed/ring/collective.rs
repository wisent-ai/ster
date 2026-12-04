//! The collectives a ring runs: the all-reduce every step's gradients and a
//! row-parallel projection's parts take, the all-gather the weights a rank
//! updated take, the gather a checkpoint takes to the ring's first member,
//! and the broadcast that hands every member the first member's NCCL
//! identifier, a sharded checkpoint's name and a rollout server's draws.
//!
//! The sums travel the bandwidth-optimal ring of Patarasuk and Yuan
//! ("Bandwidth optimal all-reduce algorithms for clusters of workstations",
//! J. Parallel Distrib. Comput. 69(2), 2009): a reduce-scatter then an
//! all-gather over one segment per member. Every segment is summed once, in
//! one order, on one member, and copied to the others, so every member ends
//! with the same bits.

use std::mem::size_of;
use std::ops::Range;

use wisent_errors::Fallible as Result;

use super::wire::{self, Tag};
use super::{Broken, Ring, receive};

/// Two disjoint ranges of `values`, the first to read and the second to
/// write.
fn disjoint(values: &mut [f32], send: Range<usize>, receive: Range<usize>) -> (&[f32], &mut [f32]) {
    if send.end <= receive.start {
        let (left, right) = values.split_at_mut(receive.start);
        (&left[send], &mut right[..receive.len()])
    } else {
        let (left, right) = values.split_at_mut(send.start);
        (&right[..send.len()], &mut left[receive])
    }
}

/// Where each of `counts`' segments starts, and where the last ends.
pub(crate) fn offsets(counts: &[usize]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut total: usize = Default::default();
    offsets.push(total);
    for count in counts {
        total += count;
        offsets.push(total);
    }
    offsets
}

/// `length` values cut into `parts` segments whose sizes differ by at most
/// one: segment `c` holds `[c · length / parts, (c + 1) · length / parts)`.
pub(crate) fn equal_counts(length: usize, parts: usize) -> Vec<usize> {
    (0..parts).map(|part| (part + 1) * length / parts - part * length / parts).collect()
}

impl Ring {
    /// Sums `values` over every member, in place.
    pub(crate) fn all_reduce_sum(&mut self, values: &mut [f32], phase: &str) -> Result<()> {
        let counts = equal_counts(values.len(), self.size());
        let owned = (self.position + 1) % self.size();
        self.reduce_scatter(values, &counts, owned, phase)?;
        self.gather_segments(values, &counts, owned, phase)
    }

    /// Every member's segment, in ring order, where the member at position
    /// `q` holds `counts[q]` values and this one's are `own`.
    pub(crate) fn all_gather(&mut self, own: &[f32], counts: &[usize], phase: &str) -> Result<Vec<f32>> {
        let offsets = offsets(counts);
        let mut all = vec![f32::default(); offsets[self.size()]];
        all[offsets[self.position]..offsets[self.position + 1]].copy_from_slice(own);
        self.gather_segments(&mut all, counts, self.position, phase)?;
        Ok(all)
    }

    /// The reduce-scatter half of the ring, leaving segment `owned` (a
    /// position, shifted per member) whole on this member: at step `s` a
    /// member sends the segment `owned − 1 − s` and adds the one its
    /// predecessor sends into `owned − 2 − s`.
    fn reduce_scatter(&mut self, values: &mut [f32], counts: &[usize], owned: usize, phase: &str) -> Result<()> {
        let size = self.size();
        let offsets = offsets(counts);
        let span = |segment: usize| offsets[segment]..offsets[segment + 1];
        for step in 0..size - 1 {
            let send = (owned + 2 * size - 1 - step) % size;
            let receive = (owned + 2 * size - 2 - step) % size;
            let (sent, received) = disjoint(values, span(send), span(receive));
            self.exchange(sent, received, true, phase)?;
        }
        Ok(())
    }

    /// The all-gather half: this member holds segment `owned` whole and every
    /// member's predecessor holds the one before; at step `s` a member sends
    /// segment `owned − s` and takes `owned − 1 − s` from its predecessor.
    fn gather_segments(&mut self, values: &mut [f32], counts: &[usize], owned: usize, phase: &str) -> Result<()> {
        let size = self.size();
        let offsets = offsets(counts);
        let span = |segment: usize| offsets[segment]..offsets[segment + 1];
        for step in 0..size - 1 {
            let send = (owned + size - step) % size;
            let receive = (owned + 2 * size - 1 - step) % size;
            let (sent, received) = disjoint(values, span(send), span(receive));
            self.exchange(sent, received, false, phase)?;
        }
        Ok(())
    }

    /// Every member's segment on the first member, in ring order, where the
    /// member at position `q` holds `counts[q]` values and this one's are
    /// `own`; `None` on every other member. Each segment travels the ring
    /// toward the first member and no member but the first holds more than
    /// one at a time.
    pub(crate) fn gather(&mut self, own: &[f32], counts: &[usize], phase: &str) -> Result<Option<Vec<Vec<f32>>>> {
        let previous = self.previous_rank();
        if self.position == usize::default() {
            let mut gathered = Vec::with_capacity(self.size());
            gathered.push(own.to_vec());
            for count in &counts[1..] {
                let mut values = vec![f32::default(); *count];
                self.take(&mut values, phase)?;
                gathered.push(values);
            }
            return Ok(Some(gathered));
        }
        for count in &counts[1..self.position] {
            if let Err(broken) = receive(&self.previous, previous, &mut self.incoming, count * size_of::<f32>()) {
                return Err(self.refuse(phase, broken));
            }
            if let Err(error) = wire::write(&self.next, Tag::Values, &self.incoming) {
                let broken = Broken::of(self.next_rank(), error);
                return Err(self.refuse(phase, broken));
            }
        }
        wire::encode(own, &mut self.outgoing);
        if let Err(error) = wire::write(&self.next, Tag::Values, &self.outgoing) {
            let broken = Broken::of(self.next_rank(), error);
            return Err(self.refuse(phase, broken));
        }
        Ok(None)
    }

    /// The first member's `bytes` on every member: it sends them, and every
    /// other member receives them into `bytes`, whose length it already
    /// holds, and passes them on.
    pub(crate) fn broadcast(&mut self, bytes: &mut [u8], phase: &str) -> Result<()> {
        let previous = self.previous_rank();
        let last = self.size() - 1;
        if self.position != usize::default() {
            if let Err(broken) = receive(&self.previous, previous, &mut self.incoming, bytes.len()) {
                return Err(self.refuse(phase, broken));
            }
            bytes.copy_from_slice(&self.incoming);
        }
        if self.position != last
            && let Err(error) = wire::write(&self.next, Tag::Values, bytes)
        {
            let broken = Broken::of(self.next_rank(), error);
            return Err(self.refuse(phase, broken));
        }
        Ok(())
    }

    /// Waits until every member reaches this point.
    pub(crate) fn barrier(&mut self, phase: &str) -> Result<()> {
        let mut arrived = [f32::default()];
        self.all_reduce_sum(&mut arrived, phase)
    }

    /// Receives the predecessor's next `Values` frame into `values`.
    fn take(&mut self, values: &mut [f32], phase: &str) -> Result<()> {
        let previous = self.previous_rank();
        let length = values.len() * size_of::<f32>();
        if let Err(broken) = receive(&self.previous, previous, &mut self.incoming, length) {
            return Err(self.refuse(phase, broken));
        }
        wire::decode(&self.incoming, values);
        Ok(())
    }

    /// Sends `send` to the successor while receiving as many values as
    /// `received` holds from the predecessor, added to it when `add`,
    /// written over it otherwise. Both directions run at once, so no member
    /// waits for its successor to read before it reads from its predecessor,
    /// whatever the size of the buffers.
    fn exchange(&mut self, send: &[f32], received: &mut [f32], add: bool, phase: &str) -> Result<()> {
        wire::encode(send, &mut self.outgoing);
        let (next_rank, previous_rank) = (self.next_rank(), self.previous_rank());
        let length = received.len() * size_of::<f32>();
        let (next, previous, outgoing, incoming) =
            (&self.next, &self.previous, &self.outgoing, &mut self.incoming);
        let (sent, taken) = std::thread::scope(|scope| {
            let sending = scope.spawn(move || wire::write(next, Tag::Values, outgoing));
            let taken = receive(previous, previous_rank, incoming, length);
            (sending.join(), taken)
        });
        // fallback: no value stands in here: a sending thread that panicked is resumed as that panic.
        let sent = sent.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        // What the predecessor said is the more telling of two failures: a
        // rank told another rank stopped names that rank.
        if let Err(broken) = taken {
            return Err(self.refuse(phase, broken));
        }
        if let Err(error) = sent {
            return Err(self.refuse(phase, Broken::of(next_rank, error)));
        }
        if add {
            wire::accumulate(&self.incoming, received);
        } else {
            wire::decode(&self.incoming, received);
        }
        Ok(())
    }
}

//! The side of the shard service that answers the other data-parallel
//! ranks: one thread accepts their connections on the listener the rings
//! were linked through, and one thread per connection answers its
//! requests in order — a fetch with this rank's shard, a push by adding the
//! values to what the step pushed before, a flush once every push before it
//! was taken.
//!
//! The shards change only in the optimizer step, and every rank passes a
//! barrier of its data-parallel group after the step and before the next
//! forward pass, so no fetch reads a shard while it is being written.

use std::mem::size_of;
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use candle_core::{DType, Tensor};

use super::super::ring::stopped;
use super::super::ring::wire::{self, Tag};

/// Every shard this rank stores, by index, and the gradients pushed to it.
#[derive(Default)]
pub(super) struct Store {
    entries: Mutex<Vec<Entry>>,
}

struct Entry {
    value: Tensor,
    pushed: Option<Vec<f32>>,
}

impl Store {
    fn entries(&self) -> MutexGuard<'_, Vec<Entry>> {
        // fallback: a poisoned lock only says another thread panicked holding it; the
        // shards it guards are whole.
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Keeps `value` as the next shard, and answers its index.
    pub(super) fn register(&self, value: Tensor) -> usize {
        let mut entries = self.entries();
        entries.push(Entry { value, pushed: None });
        entries.len() - 1
    }

    /// The values the step pushed to shard `index`, taken.
    pub(super) fn take(&self, index: usize) -> Option<Vec<f32>> {
        self.entries().get_mut(index).and_then(|entry| entry.pushed.take())
    }

    /// The values of the shard a fetch names.
    fn read(&self, payload: &[u8]) -> Result<Vec<f32>, String> {
        let index = index(payload)?;
        let entries = self.entries();
        let entry = entries.get(index).ok_or_else(|| absent(index, entries.len()))?;
        entry
            .value
            .flatten_all()
            .and_then(|flat| flat.to_dtype(DType::F32))
            .and_then(|flat| flat.to_vec1::<f32>())
            .map_err(|error| format!("reading shard {index}: {error}"))
    }

    /// Adds the values of a push to what its shard was pushed before.
    fn add(&self, payload: &[u8]) -> Result<(), String> {
        let index = index(payload)?;
        let values = &payload[size_of::<u64>()..];
        let mut entries = self.entries();
        let held = entries.len();
        let entry = entries.get_mut(index).ok_or_else(|| absent(index, held))?;
        let length = entry.value.elem_count();
        if values.len() != length * size_of::<f32>() {
            return Err(format!(
                "a gradient of {} values was pushed to shard {index}, which holds {length}",
                values.len() / size_of::<f32>()
            ));
        }
        let pushed = entry.pushed.get_or_insert_with(|| vec![f32::default(); length]);
        wire::accumulate(values, pushed);
        Ok(())
    }
}

/// The shard index a request opens with.
fn index(payload: &[u8]) -> Result<usize, String> {
    match wire::read_words(payload, 1) {
        Some((words, _)) => Ok(words[0] as usize),
        None => Err("a shard request that names no shard".to_owned()),
    }
}

fn absent(index: usize, held: usize) -> String {
    format!("shard {index} was asked for, and this rank stores {held}: the ranks loaded different models")
}

/// Answers every connection `listener` accepts from now on, with `store`'s
/// shards, as rank `rank`.
pub(super) fn serve(listener: TcpListener, store: Arc<Store>, rank: usize) {
    std::thread::spawn(move || {
        // discarded: a listener left non-blocking is looked at again until
        // a connection arrives, below.
        let _ = listener.set_nonblocking(false);
        loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    let store = Arc::clone(&store);
                    std::thread::spawn(move || answer(&stream, &store, rank));
                }
                // discarded: nothing waiting on a listener left non-blocking,
                // or a connection that failed before it was accepted, leaves
                // the listener as it was; that rank asks again or names this
                // one.
                Err(_) => std::thread::yield_now(),
            }
        }
    });
}

/// Answers one connection's requests until it closes.
fn answer(stream: &TcpStream, store: &Store, rank: usize) {
    // discarded: an accepted connection that cannot be made blocking fails
    // its first read below, and its rank names this one.
    let _ = stream.set_nonblocking(false);
    let mut payload = Vec::new();
    let mut bytes = Vec::new();
    loop {
        let Ok(header) = wire::header(stream) else {
            return;
        };
        if wire::payload(stream, header.length, &mut payload).is_err() {
            return;
        }
        let answered = match header.tag {
            Tag::Fetch => store.read(&payload).map(|values| {
                wire::encode(&values, &mut bytes);
                wire::write(stream, Tag::Values, &bytes)
            }),
            Tag::Push => store.add(&payload).map(Ok),
            Tag::Flush => Ok(wire::write(stream, Tag::Values, &[])),
            other => Err(format!("a {other:?} frame, which no shard request is")),
        };
        match answered {
            Ok(Ok(())) => {}
            // The connection broke; its rank names this one.
            Ok(Err(_)) => return,
            Err(said) => {
                // discarded: a rank that cannot be told fails its own read
                // of this connection, which closes here.
                let _ = wire::write(stream, Tag::Stopped, &stopped(rank, &said));
                return;
            }
        }
    }
}

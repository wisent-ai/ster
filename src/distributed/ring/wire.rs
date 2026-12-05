//! What travels between two ranks: frames, one after another on one TCP
//! connection, each a tag byte, the payload's length as a little-endian
//! `u64`, and the payload. Values are `f32`s, little-endian, so ranks on
//! machines of either byte order read the same numbers.

use std::io::{self, Read, Write};
use std::mem::size_of;
use std::net::TcpStream;

/// What a frame carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(in crate::distributed) enum Tag {
    /// Values of a collective, or the bytes a broadcast carries.
    Values,
    /// A rank stopped: the rank that stopped, as a `u64`, then what was
    /// observed, as UTF-8. Forwarded around the ring so every rank names it.
    Stopped,
    /// A rank introducing itself: its rank, the world size it declares, the
    /// word its purpose adds and the port its listener took, four `u64`s.
    Hello,
    /// Rank 0's answer to a hello: the `host:port` every rank listens at, in
    /// rank order, one per line, as UTF-8.
    Table,
    /// A request for one sharded tensor's part this rank holds: the tensor's
    /// index and the part, two `u64`s; answered with a `Values` frame.
    Fetch,
    /// A gradient for the shard this rank holds: the tensor's index as a
    /// `u64`, then its values, added to what the step pushed before.
    Push,
    /// Asks that every push sent before it on the connection was taken;
    /// answered with an empty `Values` frame.
    Flush,
}

impl Tag {
    fn from_byte(byte: u8) -> Option<Self> {
        [Self::Values, Self::Stopped, Self::Hello, Self::Table, Self::Fetch, Self::Push, Self::Flush]
            .into_iter()
            .find(|tag| *tag as u8 == byte)
    }
}

/// A frame's tag and its payload's length in bytes, read before its payload
/// so a payload of the wrong length is refused before it is read.
pub(in crate::distributed) struct Header {
    pub tag: Tag,
    pub length: usize,
}

/// Writes one frame to `stream`.
pub(in crate::distributed) fn write(mut stream: &TcpStream, tag: Tag, payload: &[u8]) -> io::Result<()> {
    let length = u64::try_from(payload.len()).map_err(io::Error::other)?;
    stream.write_all(&[tag as u8])?;
    stream.write_all(&length.to_le_bytes())?;
    stream.write_all(payload)?;
    stream.flush()
}

/// Reads the next frame's header from `stream`.
pub(in crate::distributed) fn header(mut stream: &TcpStream) -> io::Result<Header> {
    let mut tag = [u8::MIN];
    stream.read_exact(&mut tag)?;
    let mut length = [u8::MIN; size_of::<u64>()];
    stream.read_exact(&mut length)?;
    let tag = Tag::from_byte(tag[0]).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("a frame tagged {}, which no rank of this version sends", tag[0]),
        )
    })?;
    let length = usize::try_from(u64::from_le_bytes(length)).map_err(io::Error::other)?;
    Ok(Header { tag, length })
}

/// Reads the `length` bytes of the payload whose header was just read into
/// `buffer`, replacing what it held.
pub(in crate::distributed) fn payload(mut stream: &TcpStream, length: usize, buffer: &mut Vec<u8>) -> io::Result<()> {
    buffer.clear();
    buffer.resize(length, u8::MIN);
    stream.read_exact(buffer)
}

/// `values` as the bytes a `Values` frame carries, into `bytes`.
pub(in crate::distributed) fn encode(values: &[f32], bytes: &mut Vec<u8>) {
    bytes.clear();
    bytes.reserve(values.len() * size_of::<f32>());
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
}

/// The values of a `Values` payload, written over `values`, whose length the
/// caller checked against the payload's.
pub(in crate::distributed) fn decode(bytes: &[u8], values: &mut [f32]) {
    for (chunk, value) in bytes.chunks_exact(size_of::<f32>()).zip(values) {
        let mut word = [u8::MIN; size_of::<f32>()];
        word.copy_from_slice(chunk);
        *value = f32::from_le_bytes(word);
    }
}

/// The values of a `Values` payload added to `values`.
pub(in crate::distributed) fn accumulate(bytes: &[u8], values: &mut [f32]) {
    for (chunk, value) in bytes.chunks_exact(size_of::<f32>()).zip(values) {
        let mut word = [u8::MIN; size_of::<f32>()];
        word.copy_from_slice(chunk);
        *value += f32::from_le_bytes(word);
    }
}

/// `words` as little-endian `u64`s, for a `Hello`, a `Fetch`, a `Push` or
/// the rank of a `Stopped`.
pub(in crate::distributed) fn words(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// The little-endian `u64`s `bytes` opens with, and what follows them;
/// `None` when it holds fewer than `count`.
pub(in crate::distributed) fn read_words(bytes: &[u8], count: usize) -> Option<(Vec<u64>, &[u8])> {
    let width = size_of::<u64>();
    let head = bytes.get(..count * width)?;
    let words = head
        .chunks_exact(width)
        .map(|chunk| {
            let mut word = [u8::MIN; size_of::<u64>()];
            word.copy_from_slice(chunk);
            u64::from_le_bytes(word)
        })
        .collect();
    Some((words, &bytes[count * width..]))
}

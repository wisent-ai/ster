//! The SHA-256 digests a receipt names its inputs by (FIPS 180-4), as
//! lowercase hex.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, ErrorKind};
use std::path::{Path, PathBuf};

use wisent_errors::Fallible as Result;
use skarbiec_crypto::sha::{sha256, Digest, Sha256};

use crate::failures::cert::WEIGHTS_NONE;
use crate::failures::{file, refuse};

/// What the weights are called in a refusal of their file.
const WEIGHTS: &str = "the model weights";

/// The extension of the shards a model directory's weights are in.
const SHARD_EXTENSION: &str = "safetensors";

/// `digest` as lowercase hex, two digits per byte.
fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The SHA-256 of `bytes`.
pub fn bytes_sha256(bytes: &[u8]) -> String {
    hex(&sha256(bytes))
}

/// The SHA-256 of the file at `path` (`role` names it in a refusal), read
/// in pieces and never kept: a prompt or a response is hashed, not copied.
pub fn file_sha256(role: &str, path: &Path) -> Result<String> {
    let opened = File::open(path).map_err(|error| file::read::refusal(role, path, &error))?;
    // Weights run to hundreds of gigabytes and are never held whole: the
    // file is handed to the hash a buffer at a time, as std's reader fills it.
    let mut reader = BufReader::new(opened);
    let mut hasher = Sha256::new();
    loop {
        let read = match reader.fill_buf() {
            Ok([]) => break,
            Ok(chunk) => {
                hasher.update(chunk);
                chunk.len()
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(file::read::refusal(role, path, &error)),
        };
        reader.consume(read);
    }
    Ok(hex(&hasher.finish()))
}

/// `model.weights_sha256` of `path`. A file is hashed as it is. A
/// directory is the model's sharded checkpoint: the SHA-256 of the lines
/// `<file name> <sha256>\n`, one for every `*.safetensors` file directly in
/// it, sorted by file name, so the digest names every shard and does not
/// depend on the order the system lists them in.
pub fn weights_sha256(path: &Path) -> Result<String> {
    let metadata = fs::metadata(path).map_err(|error| file::read::refusal(WEIGHTS, path, &error))?;
    if !metadata.is_dir() {
        return file_sha256(WEIGHTS, path);
    }
    let listed = fs::read_dir(path).map_err(|error| file::read::refusal(WEIGHTS, path, &error))?;
    let mut entries = 0usize;
    let mut shards: Vec<PathBuf> = Vec::new();
    for entry in listed {
        let entry = entry.map_err(|error| file::read::refusal(WEIGHTS, path, &error))?;
        entries += 1;
        let shard = entry.path();
        if shard.is_file() && shard.extension().is_some_and(|extension| extension == SHARD_EXTENSION) {
            shards.push(shard);
        }
    }
    if shards.is_empty() {
        return Err(refuse(
            &WEIGHTS_NONE,
            &[("path", &path.display().to_string()), ("count", &entries.to_string())],
        ));
    }
    shards_sha256(&shards)
}

/// The SHA-256 of the lines `<file name> <sha256>\n`, one for each of
/// `shards`, sorted by file name: [`weights_sha256`] of a directory that
/// holds exactly these files. `ster generate --cert-policy` names the
/// checkpoint it ran by the weight files it mapped, this way.
pub fn shards_sha256(shards: &[PathBuf]) -> Result<String> {
    let mut named: Vec<(String, &Path)> = shards
        .iter()
        .map(|shard| {
            // fallback: a weight file's path ends in its name; only a path ending in
            // `..` has none, and is then named by itself.
            let name = shard.file_name().unwrap_or(shard.as_os_str());
            (name.to_string_lossy().into_owned(), shard.as_path())
        })
        .collect();
    named.sort();
    let mut lines = String::new();
    for (name, shard) in &named {
        lines.push_str(&format!("{name} {}\n", file_sha256(WEIGHTS, shard)?));
    }
    Ok(bytes_sha256(lines.as_bytes()))
}

/// The SHA-256 of a concept vector: its values as IEEE 754 binary32,
/// little-endian, in order, the bytes a steering artifact's direction is.
pub fn vector_sha256(values: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_le_bytes());
    }
    hex(&hasher.finish())
}

//! A fetched file kept as the Hub's clients keep it: its bytes once as a
//! blob named by its ETag, a snapshot entry linked to it, and the ref the
//! revision resolved to.

use super::*;

impl Repo {
    /// Write `body` as `file`'s blob and link the revision's snapshot to it.
    pub(super) fn keep(
        &self,
        file: &str,
        commit: Option<String>,
        etag: Option<String>,
        body: wolanie2::Response,
    ) -> Result<PathBuf, HubError> {
        let commit = commit.ok_or_else(|| HubError::Unreadable(format!("the Hub answered {file} without X-Repo-Commit")))?;
        let etag = etag.ok_or_else(|| HubError::Unreadable(format!("the Hub answered {file} without an ETag")))?;
        if etag.is_empty() || etag.contains(['/', '\\']) || commit.is_empty() || commit.contains(['/', '\\']) {
            return Err(HubError::Unreadable(format!(
                "the Hub answered {file} with commit {commit:?} and ETag {etag:?}, which name no cache entry"
            )));
        }
        let cached = |doing: String| move |error: io::Error| HubError::Cache { doing, error };
        let blobs = self.cache.join("blobs");
        // lifetime: the Hugging Face hub cache, shared with every `huggingface_hub` client on the
        // host: the operator's to clear (`hf cache delete`), never Ster's, since another client may
        // load the same blob; a partial file Ster could not finish is removed below.
        fs::create_dir_all(&blobs).map_err(cached(format!("creating {}", blobs.display())))?;
        let blob = blobs.join(&etag);
        let blob_held = blob
            .try_exists()
            .map_err(cached(format!("examining {}", blob.display())))?;
        if !blob_held {
            let partial = blobs.join(format!("{etag}.incomplete"));
            let fetched = (|| {
                // lifetime: the blob's partial download, renamed into the blob when whole and removed below when it is not.
                let mut out = fs::File::create(&partial).map_err(cached(format!("creating {}", partial.display())))?;
                let mut reader = body.into_reader();
                let mut chunk = vec![0u8; CHUNK];
                loop {
                    // A read that fails is the Hub's connection breaking; a write
                    // that fails is the cache refusing the file.
                    let read = reader.read(&mut chunk).map_err(HubError::Broken)?;
                    if read == 0 {
                        break;
                    }
                    out.write_all(&chunk[..read])
                        .map_err(cached(format!("writing {} from the Hub", partial.display())))?;
                }
                out.sync_all().map_err(cached(format!("flushing {}", partial.display())))?;
                fs::rename(&partial, &blob).map_err(cached(format!("moving {} into place", blob.display())))
            })();
            if let Err(error) = fetched {
                // A file the fetch could not finish is no blob: it is removed so the
                // cache keeps nothing of a failed fetch; one already gone is fine.
                if let Err(left) = fs::remove_file(&partial) {
                    if left.kind() != io::ErrorKind::NotFound {
                        return Err(HubError::Cache {
                            doing: format!("removing {} after the fetch failed ({error})", partial.display()),
                            error: left,
                        });
                    }
                }
                return Err(error);
            }
        }
        let entry = self.cache.join("snapshots").join(&commit).join(file);
        if let Some(parent) = entry.parent() {
            // lifetime: the hub cache's snapshot directory, the operator's to clear (`hf cache delete`), shared with every hub client.
            fs::create_dir_all(parent).map_err(cached(format!("creating {}", parent.display())))?;
        }
        let entry_held = entry
            .try_exists()
            .map_err(cached(format!("examining {}", entry.display())))?;
        if !entry_held {
            link(&etag, &entry, file).map_err(cached(format!("linking {} to its blob", entry.display())))?;
        }
        if commit != self.revision {
            let named = self.cache.join("refs").join(&self.revision);
            if let Some(parent) = named.parent() {
                // lifetime: the hub cache's refs directory, the operator's to clear (`hf cache delete`).
                fs::create_dir_all(parent).map_err(cached(format!("creating {}", parent.display())))?;
            }
            // lifetime: the ref naming the revision's commit in the hub cache, the operator's to clear (`hf cache delete`).
            fs::write(&named, &commit).map_err(cached(format!("writing {}", named.display())))?;
        }
        Ok(entry)
    }
}

/// Link the snapshot entry to blob `etag` with a relative symlink, as
/// `huggingface_hub` does (`../../blobs/…`, one more `..` per directory in
/// `file`); a system without symlinks keeps a copy.
fn link(etag: &str, entry: &Path, file: &str) -> io::Result<()> {
    let mut target = PathBuf::new();
    for _ in 0..file.matches('/').count() + 2 {
        target.push("..");
    }
    target.push("blobs");
    target.push(etag);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, entry)
    }
    #[cfg(not(unix))]
    {
        // fallback: the parent of a snapshot entry always exists, it was just created
        let base = entry.parent().unwrap_or(entry);
        fs::copy(base.join(target), entry).map(|_| ())
    }
}

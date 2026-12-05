//! The Hugging Face Hub, read the way its own clients read it: a model
//! repository's file list at a revision, and each file fetched into the
//! cache the Python `huggingface_hub` keeps, so a file one of them fetched
//! is found by the other.
//!
//! The cache holds, per repository `models--{org}--{name}`, each file's
//! bytes once under `blobs/{etag}`, a `snapshots/{commit}/{file}` link to
//! it, and `refs/{revision}` naming the commit a branch or tag resolved to.
//! <https://huggingface.co/docs/huggingface_hub/guides/manage-cache>

use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use dane::FromData;

/// The Hub's address when `HF_ENDPOINT` names none.
const ENDPOINT: &str = "https://huggingface.co";
/// The branch a repository serves when no revision is asked for.
const DEFAULT_REVISION: &str = "main";
/// How much of a file is moved from the Hub to the cache at a time: the
/// buffer `std::io::copy` uses.
const CHUNK: usize = 8 * 1024; /* https://doc.rust-lang.org/src/std/sys/io/mod.rs.html */
/// How many redirects inside the Hub a file is followed through.
const MOST_REDIRECTS: usize = 10; /* https://fetch.spec.whatwg.org/#http-redirect-fetch */

/// Why a Hub read did not end with the file in the cache.
#[derive(Debug)]
pub enum HubError {
    /// The Hub answered an error status, or no connection to it was made.
    Http(wolanie2::Error),
    /// The answer broke off while it was read.
    Broken(io::Error),
    /// The cache could not take the file in: what was being done, and why.
    Cache { doing: String, error: io::Error },
    /// The token `huggingface-cli login` stored could not be read: its path,
    /// and why.
    Token { path: PathBuf, error: io::Error },
    /// The Hub answered something its API does not document.
    Unreadable(String),
}

impl fmt::Display for HubError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HubError::Http(error) => write!(formatter, "{error}"),
            HubError::Broken(error) => write!(formatter, "the Hub's answer broke off: {error}"),
            HubError::Cache { doing, error } => write!(formatter, "{doing}: {error}"),
            HubError::Token { path, error } => {
                write!(formatter, "reading the Hugging Face token stored in {}: {error}", path.display())
            }
            HubError::Unreadable(said) => formatter.write_str(said),
        }
    }
}

impl std::error::Error for HubError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            HubError::Http(error) => Some(error),
            HubError::Broken(error) | HubError::Cache { error, .. } | HubError::Token { error, .. } => Some(error),
            HubError::Unreadable(_) => None,
        }
    }
}

impl From<wolanie2::Error> for HubError {
    fn from(error: wolanie2::Error) -> HubError {
        HubError::Http(error)
    }
}

/// The cache directory: `HF_HUB_CACHE`, else `HF_HOME/hub`, else
/// `~/.cache/huggingface/hub`, as `huggingface_hub` resolves it.
/// <https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhubcache>
pub fn cache_dir() -> PathBuf {
    if let Some(cache) = std::env::var_os("HF_HUB_CACHE") {
        return PathBuf::from(cache);
    }
    home().join("hub")
}

/// `HF_HOME`, else `~/.cache/huggingface`.
fn home() -> PathBuf {
    if let Some(home) = std::env::var_os("HF_HOME") {
        return PathBuf::from(home);
    }
    // fallback: a process with no HOME keeps the cache under the working directory, as a relative ~ would
    let user = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    user.join(".cache").join("huggingface")
}

/// The access token: `HF_TOKEN`, else the one `huggingface-cli login`
/// stored in `HF_HOME/token`; none reads public repositories only. A stored
/// token that cannot be read is the token's path and the system's answer.
fn token() -> Result<Option<String>, (PathBuf, io::Error)> {
    if let Ok(token) = std::env::var("HF_TOKEN") {
        if !token.trim().is_empty() {
            return Ok(Some(token.trim().to_owned()));
        }
    }
    let path = home().join("token");
    match fs::read_to_string(&path) {
        Ok(stored) => {
            let stored = stored.trim();
            Ok((!stored.is_empty()).then(|| stored.to_owned()))
        }
        // No stored token is anonymous access, which public repositories answer.
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err((path, error)),
    }
}

/// `text` percent-encoded as one URL path segment.
fn segment(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(char::from(byte)),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// One file a repository lists.
#[derive(FromData)]
pub struct Sibling {
    /// Its path in the repository.
    pub rfilename: String,
}

/// A repository's file list at one commit.
#[derive(FromData)]
pub struct RepoInfo {
    /// The commit the revision resolved to.
    pub sha: String,
    pub siblings: Vec<Sibling>,
}

/// One model repository at one revision.
pub struct Repo {
    id: String,
    revision: String,
    endpoint: String,
    token: Result<Option<String>, (PathBuf, io::Error)>,
    cache: PathBuf,
    agent: wolanie2::Agent,
}

impl Repo {
    /// `id` (`org/name`) at `revision`, its default branch when none is
    /// given, through the endpoint `HF_ENDPOINT` names.
    pub fn model(id: &str, revision: Option<&str>) -> Repo {
        let endpoint = match std::env::var("HF_ENDPOINT") {
            Ok(endpoint) if !endpoint.trim().is_empty() => endpoint.trim().trim_end_matches('/').to_owned(),
            _ => ENDPOINT.to_owned(),
        };
        Repo {
            id: id.to_owned(),
            // fallback: the Hub serves its default branch
            revision: revision.unwrap_or(DEFAULT_REVISION).to_owned(),
            endpoint,
            token: token(),
            cache: cache_dir().join(format!("models--{}", id.replace('/', "--"))),
            agent: wolanie2::AgentBuilder::new().redirects(0).build(),
        }
    }

    /// Where the file list is read.
    /// <https://huggingface.co/docs/hub/api#get-apimodelsrepoidrevisionrevision>
    pub fn info_url(&self) -> String {
        format!("{}/api/models/{}/revision/{}", self.endpoint, self.id, segment(&self.revision))
    }

    /// Where `file` is fetched from.
    pub fn file_url(&self, file: &str) -> String {
        format!("{}/{}/resolve/{}/{file}", self.endpoint, self.id, segment(&self.revision))
    }

    fn get(&self, url: &str) -> Result<wolanie2::Request, HubError> {
        let request = self.agent.get(url);
        match &self.token {
            Ok(Some(token)) => Ok(request.set("Authorization", &format!("Bearer {token}"))),
            Ok(None) => Ok(request),
            Err((path, error)) => Err(HubError::Token {
                path: path.clone(),
                error: io::Error::new(error.kind(), error.to_string()),
            }),
        }
    }

    /// The repository's file list at the revision, its request standing in
    /// the caller's open wait `_waiting`.
    pub fn info(&self, _waiting: &stado_wait::Waiting) -> Result<RepoInfo, HubError> {
        let text = self.get(&self.info_url())?.call()?.into_string().map_err(HubError::Broken)?;
        dane::from_str(&text)
            .map_err(|error| HubError::Unreadable(format!("the Hub's file list is not what its API documents: {error}")))
    }

    /// `file`, from the cache when the revision's snapshot holds it, else
    /// fetched into the cache; the path of its snapshot entry. Its requests
    /// and the body's transfer stand in the caller's open wait `_waiting`.
    pub fn file(&self, file: &str, _waiting: &stado_wait::Waiting) -> Result<PathBuf, HubError> {
        let examined = |path: &Path| {
            path.try_exists()
                .map_err(|error| HubError::Cache { doing: format!("examining {}", path.display()), error })
        };
        let named = self.cache.join("refs").join(&self.revision);
        match fs::read_to_string(&named) {
            Ok(commit) => {
                let held = self.cache.join("snapshots").join(commit.trim()).join(file);
                if examined(&held)? {
                    return Ok(held);
                }
            }
            // A revision never resolved before has no ref, and is fetched.
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(HubError::Cache { doing: format!("reading {}", named.display()), error }),
        }
        let held = self.cache.join("snapshots").join(&self.revision).join(file);
        if examined(&held)? {
            return Ok(held);
        }
        // The resolve route answers the file's commit and ETag itself, and
        // for a file in large-file storage a redirect to where its bytes
        // are, which is not sent the token.
        let mut url = self.file_url(file);
        let mut answer = self.get(&url)?.call()?;
        for _ in 0..MOST_REDIRECTS {
            if !(300..400).contains(&answer.status()) {
                break;
            }
            let location = answer
                .header("location")
                .ok_or_else(|| HubError::Unreadable(format!("the Hub redirected {url} without a Location")))?
                .to_owned();
            if location.starts_with('/') {
                url = format!("{}{location}", self.endpoint);
                answer = self.get(&url)?.call()?;
                continue;
            }
            // The commit and ETag are the Hub's answer, not the store's.
            let (commit, etag) = versions(&answer);
            let body = wolanie2::AgentBuilder::new().build().get(&location).call()?;
            return self.keep(file, commit, etag, body);
        }
        if (300..400).contains(&answer.status()) {
            return Err(HubError::Unreadable(format!("the Hub redirected {file} more than {MOST_REDIRECTS} times")));
        }
        let (commit, etag) = versions(&answer);
        self.keep(file, commit, etag, answer)
    }
}

/// The commit and the file's ETag a resolve answer states: `X-Repo-Commit`,
/// and `X-Linked-Etag` (a large-file-storage file's content hash) before
/// `ETag`, unquoted.
fn versions(answer: &wolanie2::Response) -> (Option<String>, Option<String>) {
    let etag = answer
        .header("x-linked-etag")
        .or_else(|| answer.header("etag"))
        .map(|etag| etag.trim_start_matches("W/").trim_matches('"').to_owned());
    (answer.header("x-repo-commit").map(str::to_owned), etag)
}

mod keeping;

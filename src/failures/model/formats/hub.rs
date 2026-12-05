//! Telling apart how a Hugging Face Hub request failed: the status the Hub
//! answered, a connection that was not made or broke, and a file that
//! arrived and could not be put into the cache.

use crate::runtime::hub::{cache_dir, HubError};

use super::super::{file, refuse_from};
use super::checkpoint;

/// The status a Hub request answered with, wherever in `error`'s chain the
/// HTTP client's error sits.
fn status(error: &wisent_errors::Fault) -> Option<u16> {
    error.layers().find_map(|cause| match cause.downcast_ref::<wolanie2::Error>() {
        Some(wolanie2::Error::Status(status, _)) => Some(*status),
        _ => None,
    })
}

/// Whether the Hub client failed writing into its cache, not talking to the
/// Hub.
fn cache_write(error: &wisent_errors::Fault) -> bool {
    error
        .layers()
        .any(|cause| matches!(cause.downcast_ref::<HubError>(), Some(HubError::Cache { .. })))
}

/// The refusal of a Hub request for `what` that never left: the token
/// `huggingface-cli login` stored could not be read, wherever in `error`'s
/// chain the Hub client's error sits; `Err(error)` unchanged otherwise.
fn token_unread(what: &str, error: wisent_errors::Fault) -> Result<wisent_errors::Fault, wisent_errors::Fault> {
    let unread = error.layers().find_map(|cause| match cause.downcast_ref::<HubError>() {
        Some(HubError::Token { path, error }) => Some((path.clone(), file::kind(error), error.to_string())),
        _ => None,
    });
    let Some((token, kind, said)) = unread else {
        return Err(error);
    };
    let state = file::state(&token);
    let shown = token.display().to_string();
    Ok(refuse_from(
        &checkpoint::TOKEN_UNREADABLE,
        &[
            ("what", what),
            ("token", &shown),
            ("token_state", &state),
            ("kind", &kind),
            ("error", &said),
        ],
        error,
    ))
}

/// The cache the Hub client writes into (`HF_HUB_CACHE`, else
/// `$HF_HOME/hub`, else `~/.cache/huggingface/hub`), and its state.
fn cache() -> (String, String) {
    let path = cache_dir();
    (path.display().to_string(), file::state(&path))
}

/// The cause of a Hub answer that is neither success nor "no such
/// repository": the Hub limiting this account, the Hub failing, or a status
/// that names this request wrong.
fn answered(status: u16) -> &'static wisent_errors::Cause {
    match status {
        // https://www.rfc-editor.org/rfc/rfc6585.html#section-4
        429 => &checkpoint::HUB_LIMITED,
        // https://www.rfc-editor.org/rfc/rfc9110.html#status.5xx
        500..=599 => &checkpoint::HUB_FAILING,
        _ => &checkpoint::HUB_REFUSED,
    }
}

/// The refusal of a Hub repository listing that failed: one the Hub says
/// this account cannot see (401, 403, 404) is unknown; another status is the
/// Hub limiting, failing or refusing; no status is a connection that was not
/// made or broke.
pub fn repository_refusal(
    model: &str,
    revision: Option<&str>,
    url: &str,
    error: wisent_errors::Fault,
) -> wisent_errors::Fault {
    // The Hub client asks for its default branch when no revision is given.
    let revision = match revision {
        Some(revision) => revision,
        None => "main",
    };
    let what = format!("the file list of {model} at revision {revision}");
    let error = match token_unread(&what, error) {
        Ok(refused) => return refused,
        Err(error) => error,
    };
    let shown = format!("{error:#}");
    let cause = match status(&error) {
        // https://www.rfc-editor.org/rfc/rfc9110.html#section-15.5
        Some(401 | 403 | 404) => &checkpoint::REPOSITORY_UNKNOWN,
        Some(code) => answered(code),
        None => &checkpoint::HUB_UNREACHABLE,
    };
    let code = match status(&error) {
        Some(code) => code.to_string(),
        None => "none".to_owned(),
    };
    refuse_from(
        cause,
        &[
            ("model", model),
            ("revision", revision),
            ("what", &what),
            ("url", url),
            ("status", &code),
            ("error", &shown),
        ],
        error,
    )
}

/// The refusal of fetching `name` of the Hub repository `model` from `url`,
/// which its file list named: the Hub refusing it, limiting or failing, a
/// connection that broke, or the file not written into the cache.
pub fn download_refusal(name: &str, model: &str, url: &str, error: wisent_errors::Fault) -> wisent_errors::Fault {
    let what = format!("{name} of {model}");
    let error = match token_unread(&what, error) {
        Ok(refused) => return refused,
        Err(error) => error,
    };
    let shown = format!("{error:#}");
    let (cache, cache_state) = cache();
    let cause = if cache_write(&error) {
        &checkpoint::DOWNLOAD_UNCACHED
    } else {
        match status(&error) {
            Some(code) => answered(code),
            None => &checkpoint::HUB_UNREACHABLE,
        }
    };
    let code = match status(&error) {
        Some(code) => code.to_string(),
        None => "none".to_owned(),
    };
    refuse_from(
        cause,
        &[
            ("model", model),
            ("revision", "the one listed"),
            ("file", name),
            ("what", &what),
            ("url", url),
            ("status", &code),
            ("cache", &cache),
            ("cache_state", &cache_state),
            ("error", &shown),
        ],
        error,
    )
}

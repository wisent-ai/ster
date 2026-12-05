//! Where an autoencoder's files are: a local directory, or a Hugging Face
//! repository fetched into the Hub cache, in either release layout.

use super::*;

/// The files an autoencoder was found in.
pub(super) enum Files {
    SaeLens { config: PathBuf, weights: PathBuf },
    GemmaScope { params: PathBuf },
    Neither { error: String },
}

/// The files in the local directory `source` (its folder `within`).
pub(super) fn local(source: &str, within: Option<&str>) -> Files {
    let directory = match within {
        Some(within) => Path::new(source).join(within),
        None => PathBuf::from(source),
    };
    let (config, weights, params) = (directory.join(CONFIG), directory.join(WEIGHTS), directory.join(PARAMS));
    if config.is_file() && weights.is_file() {
        Files::SaeLens { config, weights }
    } else if params.is_file() {
        Files::GemmaScope { params }
    } else {
        Files::Neither {
            error: format!("no {CONFIG} and {WEIGHTS}, and no {PARAMS}, in {}", directory.display()),
        }
    }
}

/// The files of the Hub repository `source` (its folder `within`), fetched
/// into the Hub cache: SAELens' pair when the repository has its
/// configuration, Gemma Scope's archive otherwise.
pub(super) fn remote(source: &str, within: Option<&str>, revision: Option<&str>, shown: &str) -> Result<Files> {
    let repo = Repo::model(source, revision);
    let named = |file: &str| match within {
        Some(within) => format!("{}/{file}", within.trim_end_matches('/')),
        None => file.to_owned(),
    };
    let fetch = |file: &str| {
        let waiting = stado_wait::begin(stado_wait::Kind::Network, format!("{file} of {shown}"), "the Hugging Face Hub");
        let fetched = repo.file(file, &waiting);
        waiting.settle(fetched)
    };
    let config = named(CONFIG);
    match fetch(&config) {
        Ok(config) => {
            let weights = named(WEIGHTS);
            let fetched = fetch(&weights)
                .map_err(|error| download_refusal(&weights, source, &repo.file_url(&weights), error.into()))?;
            Ok(Files::SaeLens { config, weights: fetched })
        }
        Err(config_error) => {
            let params = named(PARAMS);
            Ok(match fetch(&params) {
                Ok(params) => Files::GemmaScope { params },
                Err(params_error) => Files::Neither {
                    error: format!("{config}: {config_error}; {params}: {params_error}"),
                },
            })
        }
    }
}

/// Whether `source` names a local path rather than a Hub repository id: a
/// Hub id never starts with `/`, `.` or `~`.
pub(super) fn names_a_path(source: &str) -> bool {
    source.starts_with('/') || source.starts_with('.') || source.starts_with('~')
}

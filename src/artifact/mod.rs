//! The documents Ster reads and writes beside a model: a contrastive pair
//! set, and the steering artifact a trained direction travels in.

use std::{
    fs,
    path::{Path, PathBuf},
};

use wisent_errors::Fallible as Result;
use dane::{FromData, ToData};

use crate::failures::{file, model::vision::PAIR_IMAGES_UNREAD, pairs, refuse};

/// What a pair set is called in a refusal of its file.
const PAIR_SET: &str = "the pair set";

mod intervention;
mod steering;

pub use intervention::Intervention;
pub use steering::{LayerVector, SteeringArtifact};

pub const ARTIFACT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, ToData, FromData)]
#[data(deny_unknown_fields)]
pub struct ContrastivePair {
    /// The text both sides answer, when the set states it. Preference and
    /// reward training then render it as the user turn and each side as the
    /// assistant's answer (prompt then answer without a chat template), and
    /// score only the answer's tokens; without it each side is one whole
    /// utterance, as every set before this field was read.
    #[data(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    pub positive: String,
    pub negative: String,
    /// Images both sides are read after, in order, on a vision-language
    /// checkpoint (docs/guide/models/vision.md): their image tokens come
    /// before the prompt of each side. A relative path in the file is read
    /// from the set's own directory, and [`PairSet::load`] makes it absolute
    /// so the pair keeps meaning the same image when it is copied, merged or
    /// saved elsewhere.
    #[data(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<PathBuf>,
}

#[derive(Debug, Clone, ToData, FromData)]
#[data(deny_unknown_fields)]
pub struct PairSet {
    #[data(default)]
    pub trait_name: String,
    pub pairs: Vec<ContrastivePair>,
}

impl PairSet {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)
            .map_err(|error| file::read::refusal_or(&pairs::MISSING, PAIR_SET, path, &error))?;
        let mut value: Self = dane::from_slice(&bytes)
            .map_err(|error| file::json::refusal(PAIR_SET, pairs::FORM, path, &error))?;
        value.validate(&path.display().to_string())?;
        if value.pairs.iter().any(|pair| !pair.images.is_empty()) {
            let absolute = std::path::absolute(path).map_err(|error| file::read::refusal(PAIR_SET, path, &error))?;
            // A file just read has a parent, if only the root.
            let directory = absolute.parent().expect("a file's absolute path has a parent");
            for image in value.pairs.iter_mut().flat_map(|pair| pair.images.iter_mut()) {
                *image = directory.join(&*image);
            }
        }
        Ok(value)
    }

    /// Refuses the first pair that names images, for `purpose`, a pass that
    /// reads text only and would take its image tokens for text.
    pub fn text_only(&self, purpose: &str) -> Result<()> {
        match self.pairs.iter().enumerate().find(|(_, pair)| !pair.images.is_empty()) {
            Some((index, pair)) => Err(refuse(
                &PAIR_IMAGES_UNREAD,
                &[
                    ("index", &index.to_string()),
                    ("label", match self.trait_name.trim() { "" => "(unnamed)", name => name }),
                    ("purpose", purpose),
                    ("count", &pair.images.len().to_string()),
                    ("images", &format!("{:?}", pair.images)),
                ],
            )),
            None => Ok(()),
        }
    }

    /// Checks the two content invariants every consumer of a pair set relies on.
    ///
    /// `label` is the identity quoted in the refusal sentence. Callers that read
    /// from disk pass the path; callers that validate an in-memory set built from
    /// an API request pass whatever names it in the operator's mental model. The
    /// two causes below carry the sentences the runbook publishes, so they stay
    /// byte-identical inside the refusal regardless of which caller triggers them.
    pub fn validate(&self, label: &str) -> Result<()> {
        if self.pairs.is_empty() {
            return Err(refuse(&pairs::EMPTY, &[("label", label), ("trait", &self.trait_name)]));
        }
        for (index, pair) in self.pairs.iter().enumerate() {
            let side = if pair.positive.trim().is_empty() {
                "positive"
            } else if pair.negative.trim().is_empty() {
                "negative"
            } else {
                continue;
            };
            return Err(refuse(
                &pairs::BLANK,
                &[
                    ("label", label),
                    ("index", &index.to_string()),
                    ("side", side),
                ],
            ));
        }
        Ok(())
    }

    /// Writes the pair set as pretty JSON with a trailing newline.
    ///
    /// Steering artifacts are compact because nobody reads them, but pair files are
    /// hand-edited and diffed in review, so the extra bytes buy a readable file and
    /// a one-line-per-change diff. The trailing newline keeps POSIX tooling happy.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate(&path.display().to_string())?;
        // `Path::parent` yields an empty path for a bare file name; creating that
        // directory fails, so only create a parent that actually names one.
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            // lifetime: the directory of the pair set the caller names, kept as the caller's.
            fs::create_dir_all(parent).map_err(|error| {
                let left = "nothing was written";
                file::write::refusal("creating the directory of", PAIR_SET, path, left, &error)
            })?;
        }
        let mut bytes = crate::json::pretty(self).into_bytes();
        bytes.push(b'\n');
        // lifetime: the pair set file the caller names, kept until the caller removes it.
        let mut opened = fs::File::create(path).map_err(|error| {
            let left = "nothing was written, and a set already there is unchanged";
            file::write::refusal("opening for writing", PAIR_SET, path, left, &error)
        })?;
        std::io::Write::write_all(&mut opened, &bytes).map_err(|error| {
            let left = "the file was emptied and holds only part of the set";
            file::write::refusal("writing", PAIR_SET, path, left, &error)
        })
    }
}

/// What a JSON document on disk turns out to be, recognised by the fields one
/// product's document carries and the other's never does.
///
/// Both halves of Ster write JSON an operator names with a flag, and on
/// `generate` the two flags sit beside each other. Handing one to the other
/// used to escape as serde's own message — "missing field `rank` at line 1
/// column 207003" — which names a field of the type that failed to parse, a
/// byte offset into a file nobody will open, and nothing about the mistake
/// that was actually made. Recognising the foreign document first costs one
/// `Value` parse on a path that is about to parse the same bytes anyway, and
/// buys a sentence naming both ends of it.
///
/// The distinguishing fields are the honest ones: a steering artifact is a
/// trait and a set of per-layer vectors, an adapter sidecar is a rank and a
/// set of projections, and neither has ever carried the other's pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Document {
    Steering,
    AdapterSidecar,
    /// Anything else, including bytes that are not JSON at all. Recognition
    /// only exists to redirect a confusable document; everything it does not
    /// recognise goes on to the real loader and gets the real parse error.
    Unrecognised,
}

impl Document {
    pub fn recognise(bytes: &[u8]) -> Self {
        let Ok(dane::Value::Object(fields)) = dane::from_slice(bytes) else {
            return Self::Unrecognised;
        };
        if fields.contains_key("trait_name") && fields.contains_key("vectors") {
            Self::Steering
        } else if fields.contains_key("rank") && fields.contains_key("targets") {
            Self::AdapterSidecar
        } else {
            Self::Unrecognised
        }
    }
}

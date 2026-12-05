//! Exporting hidden representations for a plain list of prompts, and the
//! document that file format is.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use wisent_errors::Fallible as Result;
use dane::{FromData, ToData};

use crate::failures::{file, workflow::prompts as causes};
use crate::runtime::Runtime;

use super::{position::Position, progress};

/// What the written file is, for the `ster.file` refusals that name it.
const OUTPUT: &str = concat!("the activations ", crate::own_program!(), " extract writes");

/// Every prompt's states at `layers`, each read keeping `position` (`last`
/// or `mean`; a prompt set holds no pair to read `answer-mean` from),
/// written to `output` with the position recorded.
pub fn extract(
    runtime: &Runtime,
    prompts: &PromptSet,
    output: &Path,
    layers: &[usize],
    position: Position,
) -> Result<()> {
    position.check_pairless()?;
    // Activations are read from text; an image's tokens would be read as text.
    prompts.text_only("extract activations of")?;
    let mut records = Vec::with_capacity(prompts.prompts.len());
    for (index, prompt) in prompts.prompts.iter().enumerate() {
        let number = index + 1;
        progress(format!(
            "extracting prompt {number}/{}",
            prompts.prompts.len()
        ));
        let activations = position.read_text(runtime, prompt, layers)?;
        for (layer, values) in &activations {
            if let Some((position, value)) = values
                .iter()
                .enumerate()
                .find(|(_, value)| !value.is_finite())
            {
                return Err(crate::failures::refuse(
                    &causes::STATES_NOT_FINITE,
                    &[
                        ("index", &index.to_string()),
                        ("prompts", &prompts.prompts.len().to_string()),
                        ("layer", &layer.to_string()),
                        ("position", &position.to_string()),
                        ("width", &values.len().to_string()),
                        ("value", &value.to_string()),
                        ("precision", runtime.precision().name()),
                        ("output", &output.display().to_string()),
                    ],
                ));
            }
        }
        records.push(ActivationRecord {
            prompt: prompt.clone(),
            layers: activations.into_iter().collect(),
        });
    }
    let artifact = ActivationArtifact {
        schema_version: 1,
        product: "ster".to_owned(),
        model: runtime.model_id.clone(),
        model_revision: runtime.revision.clone(),
        hidden_size: runtime.hidden_size(),
        position: position.name().to_owned(),
        records,
    };
    let left = format!(
        "nothing was written; the {} prompts were read and are not kept",
        prompts.prompts.len()
    );
    if let Some(parent) = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        // lifetime: the directory of the activations file the operator names, kept as theirs.
        fs::create_dir_all(parent).map_err(|error| {
            file::write::refusal("creating the directory of", OUTPUT, output, &left, &error)
        })?;
    }
    // lifetime: the activations file the operator names, kept until they remove it.
    fs::write(output, crate::json::compact(&artifact).into_bytes())
        .map_err(|error| file::write::refusal("writing", OUTPUT, output, &left, &error))
}

/// A bare list of prompts: `{"prompts": ["…"]}`.
///
/// `extract` defined this shape and policy optimization reads the same file,
/// so it is one public type rather than two structs that agree by accident.
/// A prompt set states what to ask; what to do with the answers is the
/// command's business.
///
/// A prompt is a string, or `{"prompt": "…", "images": ["a.png"]}` on a
/// vision-language checkpoint (docs/guide/models/vision.md); `images[i]`
/// are prompt `i`'s, made absolute from the set's directory, and empty for
/// a plain string.
#[derive(Debug, Clone, FromData)]
#[data(from = "Stated")]
pub struct PromptSet {
    pub prompts: Vec<String>,
    pub images: Vec<Vec<PathBuf>>,
}

/// A prompt set as its file states it.
#[derive(FromData)]
struct Stated {
    prompts: Vec<Entry>,
}

/// One prompt as its file states it: text alone, or text and its images.
#[derive(FromData)]
#[data(untagged)]
enum Entry {
    Text(String),
    #[data(deny_unknown_fields)]
    Shown { prompt: String, images: Vec<PathBuf> },
}

impl From<Stated> for PromptSet {
    fn from(stated: Stated) -> Self {
        let (prompts, images) = stated
            .prompts
            .into_iter()
            .map(|entry| match entry {
                Entry::Text(prompt) => (prompt, Vec::new()),
                Entry::Shown { prompt, images } => (prompt, images),
            })
            .unzip();
        Self { prompts, images }
    }
}

impl PromptSet {
    pub fn load(path: &Path) -> Result<Self> {
        let role = "the prompt set";
        let bytes = fs::read(path)
            .map_err(|error| file::read::refusal_or(&causes::MISSING, role, path, &error))?;
        let mut value: Self = dane::from_slice(&bytes)
            .map_err(|error| file::json::refusal(role, causes::FORM, path, &error))?;
        if value.prompts.is_empty() {
            return Err(crate::failures::refuse(
                &causes::NONE,
                &[
                    ("path", &path.display().to_string()),
                    ("state", &file::state(path)),
                ],
            ));
        }
        if value.images.iter().any(|images| !images.is_empty()) {
            let absolute = std::path::absolute(path).map_err(|error| file::read::refusal(role, path, &error))?;
            // A file just read has a parent, if only the root.
            let directory = absolute.parent().expect("a file's absolute path has a parent");
            for image in value.images.iter_mut().flatten() {
                *image = directory.join(&*image);
            }
        }
        Ok(value)
    }

    /// Refuses the first prompt that names images, for `purpose`, a command
    /// that reads its prompts as text only.
    pub fn text_only(&self, purpose: &str) -> Result<()> {
        match self.images.iter().enumerate().find(|(_, images)| !images.is_empty()) {
            Some((index, images)) => Err(crate::failures::refuse(
                &crate::failures::model::vision::PROMPT_IMAGES_UNREAD,
                &[
                    ("index", &index.to_string()),
                    ("purpose", purpose),
                    ("count", &images.len().to_string()),
                    ("images", &format!("{images:?}")),
                ],
            )),
            None => Ok(()),
        }
    }
}

#[derive(Debug, ToData)]
struct ActivationArtifact {
    schema_version: u32,
    product: String,
    model: String,
    model_revision: Option<String>,
    hidden_size: usize,
    /// The positions each record's states were read at: `last` or `mean`.
    position: String,
    records: Vec<ActivationRecord>,
}

#[derive(Debug, ToData)]
struct ActivationRecord {
    prompt: String,
    layers: BTreeMap<usize, Vec<f32>>,
}

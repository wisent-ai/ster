//! The input formats a trainer reads, and how a run turns them into the
//! padded rows one forward pass takes.

use std::path::{Path, PathBuf};

use wisent_errors::Fallible as Result;
use dane::FromData;

use crate::chat::OwnedTurn;
use crate::failures::{
    file, refuse,
    tune::examples::{BLANK, EMPTY, FORM, MISSING, SYSTEM_BLANK},
};

/// What an example set is called in a refusal of its file.
const ROLE: &str = "the example set";

// MARK: - Example sets

#[derive(Debug, Clone, FromData)]
pub struct Example {
    /// The system turn the model is served with, when it is served with one.
    /// Only a chat template knows where a system turn goes, so an example
    /// carrying one is refused on a run whose template is absent or off.
    #[data(default)]
    pub system: Option<String>,
    pub prompt: String,
    pub completion: String,
    /// Images the model reads before the prompt, in order, on a
    /// vision-language checkpoint (docs/guide/models/vision.md). A
    /// relative path is read from the example set's own directory.
    #[data(default)]
    pub images: Vec<PathBuf>,
    /// A whole conversation in the chat format
    /// (docs/guide/models/chat-format.md) — its system, user, assistant and
    /// tool turns, with each assistant turn's reasoning and tool calls —
    /// read from a row of `messages`; empty for an example of one prompt
    /// and completion, which then leave `prompt` and `completion` empty.
    /// Every assistant turn is a target.
    #[data(skip)]
    pub messages: Vec<OwnedTurn>,
    /// The tools a conversation's system turn declares, as OpenAI lists them.
    #[data(skip)]
    pub tools: Option<dane::Value>,
}

#[derive(Debug, Clone, FromData)]
pub struct ExampleSet {
    #[data(default)]
    pub name: String,
    pub examples: Vec<Example>,
}

impl ExampleSet {
    pub fn load(path: &Path) -> Result<Self> {
        let shown = path.display().to_string();
        let bytes = std::fs::read(path)
            .map_err(|error| file::read::refusal_or(&MISSING, ROLE, path, &error))?;
        // `{"examples": [...]}` is Ster's own set; a list or JSON Lines of rows is
        // a set another trainer publishes (`imported.rs`).
        let (name, rows) = match dane::from_slice::<dane::Value>(&bytes) {
            // A set whose examples include a conversation is read as rows,
            // each its own form (`imported.rs`), under the set's name.
            Ok(dane::Value::Object(set))
                if set.get("examples").and_then(dane::Value::as_array).is_some_and(|rows| {
                    rows.iter().any(|row| row.get("messages").is_some())
                }) =>
            {
                // fallback: a set with no name is read under the empty one; its examples are known to be an array (checked above).
                let name = set.get("name").and_then(dane::Value::as_str).unwrap_or_default().to_owned();
                (name, set["examples"].as_array().cloned().unwrap_or_default())
            }
            Ok(dane::Value::Object(set)) if set.contains_key("examples") => {
                // Read from the bytes, so a refusal names the line and column it stopped at.
                let mut value: Self = dane::from_slice(&bytes)
                    .map_err(|error| file::json::refusal(ROLE, FORM, path, &error))?;
                value.validate(&shown)?;
                value.place_images(path);
                return Ok(value);
            }
            Ok(dane::Value::Array(rows)) => (String::new(), rows),
            Ok(row) => (String::new(), vec![row]),
            Err(error) => (
                String::new(),
                super::imported::lines(&bytes).ok_or_else(|| file::json::refusal(ROLE, FORM, path, &error))?,
            ),
        };
        let mut value = Self { name, examples: super::imported::examples(&rows, &shown)? };
        value.validate(&shown)?;
        value.place_images(path);
        Ok(value)
    }

    /// Every relative image path read from the directory of the set's file
    /// at `path`, rather than from wherever the run was started.
    fn place_images(&mut self, path: &Path) {
        // fallback: a path with no parent ("" or a root) names no directory
        // to read from, so its images are read as they are written.
        let directory = path.parent().unwrap_or(Path::new(""));
        for example in &mut self.examples {
            for image in &mut example.images {
                if image.is_relative() {
                    *image = directory.join(&*image);
                }
            }
        }
    }

    /// Checks the two content invariants every consumer of an example set
    /// relies on.
    ///
    /// `label` is the identity quoted in the refusal sentence, exactly as
    /// `PairSet::validate` uses it: the loader passes the path, and a caller
    /// validating a set assembled from an API request passes whatever names it
    /// to the operator. Both sentences are published in the runbook, so they
    /// must stay byte-identical regardless of which caller triggers them.
    pub fn validate(&self, label: &str) -> Result<()> {
        if self.examples.is_empty() {
            return Err(refuse(&EMPTY, &[("label", label), ("name", &self.name)]));
        }
        let blank = |text: &str| text.trim().is_empty();
        if let Some((index, example)) = self
            .examples
            .iter()
            .enumerate()
            .find(|(_, example)| {
                example.messages.is_empty() && (blank(&example.prompt) || blank(&example.completion))
            })
        {
            return Err(refuse(
                &BLANK,
                &[
                    ("label", label),
                    ("index", &index.to_string()),
                    ("prompt", &format!("{:?}", example.prompt)),
                    ("completion", &format!("{:?}", example.completion)),
                ],
            ));
        }
        if let Some((index, system)) = self.examples.iter().enumerate().find_map(|(index, example)| {
            example
                .system
                .as_deref()
                .filter(|system| blank(system))
                .map(|system| (index, system))
        }) {
            return Err(refuse(
                &SYSTEM_BLANK,
                &[
                    ("label", label),
                    ("index", &index.to_string()),
                    ("system", &format!("{system:?}")),
                ],
            ));
        }
        Ok(())
    }

    /// How the set names itself in a refusal when it never came from a file.
    pub(crate) fn label(&self) -> String {
        match self.name.trim() {
            "" => "(unnamed)".to_owned(),
            name => name.to_owned(),
        }
    }
}

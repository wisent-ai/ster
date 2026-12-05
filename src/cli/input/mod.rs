//! Native requests deserialize the actual CLI arguments, not a second schema.

mod tiles;

pub(crate) use tiles::TileArgs;

use std::path::Path;

use wisent_errors::Fallible as Result;
use ster::{failures::request::require, workflow::parse_layers};

use super::ModelArgs;

pub(crate) trait InputCheck {
    fn check(&self) -> Result<()>;
}

/// The operation, request field and CLI flag a check's `label` names:
/// `"tune/sft examples"` is field `examples` of `tune/sft`, read by
/// `--examples`; a bare `"model"` is a field every tuning operation shares.
fn named(label: &str) -> (&str, &str, String) {
    let (operation, field) = match label.rsplit_once(' ') {
        Some(parts) => parts,
        None => ("tune", label),
    };
    let mut flag = String::from("--");
    for character in field.chars() {
        if character.is_ascii_uppercase() {
            flag.push('-');
            flag.push(character.to_ascii_lowercase());
        } else {
            flag.push(character);
        }
    }
    let named = (operation, field, flag);
    named
}

pub(super) fn required_text(value: &str, label: &str) -> Result<()> {
    let (operation, field, flag) = named(label);
    require(value, operation, field, "a nonempty value", &flag)
}

pub(super) fn required_path(value: &Path, label: &str) -> Result<()> {
    let (operation, field, flag) = named(label);
    require(&value.to_string_lossy(), operation, field, "a nonempty path", &flag)
}

impl InputCheck for ModelArgs {
    fn check(&self) -> Result<()> {
        required_text(&self.model, "model")?;
        if let Some(revision) = &self.revision {
            required_text(revision, "revision")?;
        }
        Ok(())
    }
}

/// The layers a `--layers` selection names on a model of `count` layers;
/// none given selects every layer, as `all` does.
pub(crate) fn layers(given: Option<&str>, count: usize) -> Result<Vec<usize>> {
    match given {
        Some(given) => parse_layers(given, count),
        None => parse_layers("all", count),
    }
}

//! `ster vector combine`: one steering artifact written as the weighted sum
//! of others, with directions projected out.

use std::path::{Path, PathBuf};

use wisent_errors::Fallible as Result;
use ster::{
    SteeringArtifact,
    failures::{refuse, workflow::combine::TERM_UNREADABLE},
    workflow,
};

/// `ster vector combine`
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct CombineArgs {
    /// An artifact and the weight its directions are added at, path:weight;
    /// repeat it for every term.
    #[arg(long, allow_hyphen_values = true)]
    term: Vec<String>,
    /// An artifact whose direction at each layer it carries is written out
    /// of the sum there; repeat it for several.
    #[arg(long)]
    orthogonal_to: Vec<PathBuf>,
    #[arg(long, help = concat!("The trait the combined artifact is named for; ", ster::own_name!(), " assumes none"))]
    trait_name: String,
    #[arg(long, help = concat!("Output ", ster::own_name!(), " steering artifact"))]
    output: PathBuf,
}

/// The path and weight of the term `given`, `path:weight`, the weight after
/// the last colon so a path may hold one.
fn term(given: &str) -> Result<(PathBuf, f64)> {
    let refused = |why: &str| refuse(&TERM_UNREADABLE, &[("given", given), ("why", why)]);
    let (path, weight) = given.rsplit_once(':').ok_or_else(|| refused("names no weight after a colon"))?;
    if path.is_empty() {
        return Err(refused("names no artifact before its weight"));
    }
    let weight = weight
        .trim()
        .parse::<f64>()
        // discarded: a value that is no number is none
        .ok()
        .filter(|weight| weight.is_finite())
        .ok_or_else(|| refused("has a weight that is not a finite number"))?;
    Ok((PathBuf::from(path), weight))
}

pub(in crate::cli) fn combine(args: CombineArgs) -> Result<()> {
    let CombineArgs { term: terms, orthogonal_to, trait_name, output } = args;
    let read = terms.iter().map(|given| term(given)).collect::<Result<Vec<_>>>()?;
    let artifacts = read
        .iter()
        .map(|(path, _)| SteeringArtifact::load(path))
        .collect::<Result<Vec<_>>>()?;
    let projected = orthogonal_to
        .iter()
        .map(|path| SteeringArtifact::load(path))
        .collect::<Result<Vec<_>>>()?;
    let shown = |path: &Path| path.display().to_string();
    let terms: Vec<workflow::Term<'_>> = artifacts
        .iter()
        .zip(&read)
        .map(|(artifact, (path, weight))| workflow::Term { artifact, path: shown(path), weight: *weight })
        .collect();
    let orthogonal: Vec<(&SteeringArtifact, String)> = projected.iter().zip(&orthogonal_to).map(|(artifact, path)| (artifact, shown(path))).collect();
    let combined = workflow::combine(&terms, &orthogonal, &trait_name)?;
    combined.save(&output)?;
    super::super::answer(&workflow::artifact_summary(&combined))
}

//! `ster errors check`: the catalogue held to the declaration rules, to the
//! tests this checkout holds, and to the commands the binary answers.

use std::collections::BTreeSet;
use std::path::Path;

use dane::{Value, json};
use wisent_errors::{Operation, catalogue_problems};

use super::{catalogue, operations};
use crate::names::PROGRAM;

/// The commands no functionality names as an entry: `ster <command>` is no
/// entry's first words.
fn uncatalogued<'a>(operations: &[&Operation], commands: &'a [String]) -> Vec<&'a str> {
    commands
        .iter()
        .map(String::as_str)
        .filter(|name| {
            let entry = format!("{PROGRAM} {name}");
            !operations.iter().any(|operation| {
                operation
                    .entries
                    .iter()
                    .any(|named| *named == entry || named.starts_with(&format!("{entry} ")))
            })
        })
        .collect()
}

/// Every declared test `repository` does not hold, by its declared path:
/// the file the cause names is absent, unreadable, or never names the test.
/// A functionality another package declares (`wisent-errors.telemetry.*`)
/// names tests in that package's repository, which runs them; only Ster's own
/// are held to this checkout.
fn missing_tests(operations: &[&Operation], repository: &Path) -> Vec<(String, String)> {
    let mut missing = Vec::new();
    for operation in operations
        .iter()
        .filter(|operation| operation.id.starts_with("ster."))
    {
        for cause in operation.causes {
            let Some((file, name)) = cause.test.split_once("::") else {
                // Operation::problems already refuses a test without `::`.
                continue;
            };
            let path = repository.join(file);
            let finding = match std::fs::read_to_string(&path) {
                Ok(text) if text.contains(name) => continue,
                Ok(_) => format!(
                    "{} {}: {} does not name the declared test '{name}'; write the test there, correct the declaration, or list {} in the untested baseline",
                    operation.id,
                    cause.id,
                    path.display(),
                    cause.test
                ),
                Err(error) => format!(
                    "{} {}: the declared test file {} could not be read ({error}); write the test there, correct the declaration, or list {} in the untested baseline",
                    operation.id,
                    cause.id,
                    path.display(),
                    cause.test
                ),
            };
            missing.push((cause.test.to_owned(), finding));
        }
    }
    missing
}

/// One baseline file: a JSON list of strings.
fn baseline(path: Option<&Path>, what: &str) -> wisent_errors::Fallible<BTreeSet<String>> {
    let Some(path) = path else {
        return Ok(BTreeSet::new());
    };
    let role = format!("the {what} baseline");
    let text = std::fs::read_to_string(path).map_err(|error| {
        super::file::read::refusal_or(&catalogue::BASELINE_MISSING, &role, path, &error)
    })?;
    dane::from_str(&text)
        .map_err(|error| super::file::json::refusal(&role, catalogue::BASELINE_FORM, path, &error))
}

/// Every declaration problem, every problem only the whole catalogue shows,
/// with `repository` every declared test that checkout does not hold unless
/// the `untested` baseline lists it, and every command of `commands` no
/// functionality names unless the `uncatalogued` baseline lists it. Both
/// baselines may only shrink: an entry no longer needed is a finding too.
/// Refuses with the findings in the answer when there is one.
pub fn check(
    repository: Option<&Path>,
    uncatalogued_baseline: Option<&Path>,
    untested_baseline: Option<&Path>,
    commands: &[String],
) -> wisent_errors::Fallible<Value> {
    let allowed_commands = baseline(uncatalogued_baseline, "uncatalogued-command")?;
    let allowed_tests = baseline(untested_baseline, "untested-cause")?;
    let operations = operations();
    let mut findings: Vec<String> = operations
        .iter()
        .flat_map(|operation| operation.problems())
        .collect();
    findings.extend(catalogue_problems(&operations));
    let mut untested = Vec::new();
    if let Some(repository) = repository {
        let missing = missing_tests(&operations, repository);
        for (test, finding) in &missing {
            if allowed_tests.contains(test) {
                untested.push(test.clone());
            } else {
                findings.push(finding.clone());
            }
        }
        for test in &allowed_tests {
            if !missing.iter().any(|(missing, _)| missing == test) {
                findings.push(format!(
                    "the untested baseline still lists {test}, but no declared cause is missing that test; remove it from the baseline"
                ));
            }
        }
    }
    let uncatalogued = uncatalogued(&operations, commands);
    for command in &uncatalogued {
        if !allowed_commands.contains(*command) {
            findings.push(format!(
                "{PROGRAM} {command}: no functionality names it as an entry, so its failures are declared nowhere; declare them in src/failures"
            ));
        }
    }
    for command in &allowed_commands {
        if !uncatalogued.contains(&command.as_str()) {
            findings.push(format!(
                "the uncatalogued baseline still allows {PROGRAM} {command}, but a functionality names it now; remove it from the baseline"
            ));
        }
    }
    let answer = json!({
        "ok": findings.is_empty(),
        "functionalities": operations.len(),
        "causes": operations.iter().map(|operation| operation.causes.len()).sum::<usize>(),
        "uncatalogued_commands": uncatalogued,
        "untested_causes": untested,
        "findings": findings,
    });
    Ok(answer)
}

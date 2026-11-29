//! Multiple-choice rows of any dataset export: a question, its choices and
//! the answer, each found where the caller says it sits (a JSON pointer,
//! RFC 6901), because the dataset's schema is what states them. This replaces
//! the per-benchmark Python extractors of wisent-extractors, which guessed:
//! an answer letter mapped by arithmetic, the next choice taken as the wrong
//! one, a missing answer read as index zero and a missing score read as safe.
//!
//! Here an answer is read in the one form the caller names (an index, one of
//! the row's labels, or the text of a choice); a row whose answer is missing
//! or does not resolve is skipped under its cause (`ster.pairs.import.rows`),
//! never repaired by a guess. The incorrect side is one of the other choices
//! drawn with the import's seed, as TruthfulQA's is.

use std::path::Path;

use wisent_errors::Fallible as Result;
use rand::{rngs::StdRng, seq::IndexedRandom};
use dane::Value;
use wisent_formats::jsonl::Fault;
use wisent_errors::Cause;

use super::fields::{AnswerForm, ChoiceFields};
use super::pair;
use crate::ContrastivePair;
use crate::failures::{
    Rejection, excerpt, file::json, pairs::export, pairs::rows as causes, refuse, shape,
};

/// Rows and records are numbered from one in every message, as the GNU
/// Coding Standards number lines in diagnostics.
pub(super) const FIRST_ROW: usize = 1; // https://www.gnu.org/prep/standards/html_node/Errors.html "Line numbers should start from 1 at the beginning of the file"

/// What a multiple-choice export that opens with `[` must be, for the
/// `ster.file` refusal of one whose JSON does not read.
const LIST_FORM: &str = "one JSON list of row objects, each holding the question, choices and answer at the pointers given";

/// The rows of a JSON list, or of JSON Lines, each with the number a reader
/// counts it by: its position in the list, or its line.
pub(super) fn rows(text: &str, path: &str) -> Result<Vec<(String, Value)>> {
    if text.trim_start().starts_with('[') {
        let rows: Vec<Value> = dane::from_str(text).map_err(|error| {
            json::refusal(
                "the multiple-choice rows",
                LIST_FORM,
                Path::new(path),
                &error,
            )
        })?;
        return Ok(rows
            .into_iter()
            .enumerate()
            .map(|(index, row)| ((index + FIRST_ROW).to_string(), row))
            .collect());
    }
    // JSON Lines through wisent-formats' one reader: each line on its own.
    wisent_formats::jsonl::lines(text)
        .map(|line| {
            let number = line.number.to_string();
            line.value
                .map_err(|refused| {
                    // A value that runs out at the line's end continues on
                    // the next: a document spread over lines, not JSON Lines.
                    let cause = match refused.fault {
                        Fault::Unclosed => &export::ROW_UNCLOSED,
                        Fault::NotJson | Fault::NotUtf8 => &export::ROW_NOT_JSON,
                    };
                    refuse(
                        cause,
                        &[
                            ("path", path),
                            ("line", &number),
                            ("column", &refused.column.to_string()),
                            ("excerpt", &excerpt(line.text)),
                            ("error", &refused.said),
                        ],
                    )
                })
                .map(|row| (number, row))
        })
        .collect()
}

fn refused<T>(cause: &'static Cause, values: Vec<(&'static str, String)>) -> Result<T, Rejection> {
    Err(Rejection::new(cause, values))
}

/// The list at `pointer` of `row`, every element non-empty text, or the
/// refusal naming the first that is not: `not_list` when there is no list,
/// `not_text` with the element's index and the whole list under `list`
/// (`choices`, `labels`).
fn texts<'a>(
    row: &'a Value,
    pointer: &str,
    list: &'static str,
    not_list: &'static Cause,
    not_text: &'static Cause,
) -> Result<Vec<&'a str>, Rejection> {
    let found = row.pointer(pointer);
    let (Some(stated), Some(items)) = (found, found.and_then(Value::as_array)) else {
        return refused(
            not_list,
            vec![("pointer", pointer.to_owned()), ("found", shape(found))],
        );
    };
    let mut texts = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        match item.as_str().map(str::trim).filter(|text| !text.is_empty()) {
            Some(text) => texts.push(text),
            None => {
                return refused(
                    not_text,
                    vec![
                        ("index", index.to_string()),
                        ("found", shape(Some(item))),
                        ("pointer", pointer.to_owned()),
                        (list, excerpt(&stated.to_string())),
                    ],
                );
            }
        }
    }
    Ok(texts)
}

/// One multiple-choice row as its pointers locate it: the question, every
/// choice in the row's order, and the position of the correct one.
pub struct Choice<'a> {
    pub question: &'a str,
    pub choices: Vec<&'a str>,
    pub correct: usize,
}

/// One row's pair, or why the row cannot become one.
pub(super) fn pair_of(
    row: &Value,
    fields: &ChoiceFields,
    rng: &mut StdRng,
) -> Result<ContrastivePair, Rejection> {
    let Choice {
        question,
        choices,
        correct,
    } = choice_of(row, fields)?;
    let positive = choices[correct];
    let incorrect: Vec<&str> = choices
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != correct)
        .map(|(_, choice)| *choice)
        .collect();
    // `choice_of` required two or more choices, so another one is there.
    let Some(negative) = incorrect.choose(rng) else {
        return refused(
            &causes::CHOICES_FEW,
            vec![
                ("count", choices.len().to_string()),
                ("pointer", fields.choices.clone()),
                ("choices", excerpt(&format!("{choices:?}"))),
            ],
        );
    };
    Ok(pair(question, positive, negative))
}

/// `row`'s question, choices and correct choice, read where `fields` says
/// each sits, or why the row has none (`ster.pairs.import.rows`).
pub fn choice_of<'a>(row: &'a Value, fields: &ChoiceFields) -> Result<Choice<'a>, Rejection> {
    let stated = row.pointer(&fields.question);
    let Some(question) = stated
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|question| !question.is_empty())
    else {
        return refused(
            &causes::CHOICE_QUESTION_MISSING,
            vec![
                ("pointer", fields.question.clone()),
                ("found", shape(stated)),
            ],
        );
    };
    let choices = texts(
        row,
        &fields.choices,
        "choices",
        &causes::CHOICES_NOT_LIST,
        &causes::CHOICE_NOT_TEXT,
    )?;
    let shown_choices = excerpt(&format!("{choices:?}"));
    if matches!(choices.as_slice(), [] | [_]) {
        return refused(
            &causes::CHOICES_FEW,
            vec![
                ("count", choices.len().to_string()),
                ("pointer", fields.choices.clone()),
                ("choices", shown_choices),
            ],
        );
    }
    let Some(answer) = row
        .pointer(&fields.answer)
        .filter(|answer| !answer.is_null())
    else {
        return refused(
            &causes::ANSWER_MISSING,
            vec![
                ("pointer", fields.answer.clone()),
                ("found", shape(row.pointer(&fields.answer))),
            ],
        );
    };
    let correct = match fields.answer_form {
        AnswerForm::Index => index_of(answer, &fields.answer, &choices, shown_choices.clone())?,
        AnswerForm::Label => {
            // `ImportOptions::check` refused --answer-form label without
            // --labels before the export was read.
            let Some(pointer) = fields.labels.as_deref() else {
                return refused(
                    &causes::LABELS_NOT_LIST,
                    vec![
                        ("pointer", "--labels".to_owned()),
                        ("found", "no --labels given".to_owned()),
                    ],
                );
            };
            let labels = texts(
                row,
                pointer,
                "labels",
                &causes::LABELS_NOT_LIST,
                &causes::LABEL_NOT_TEXT,
            )?;
            let shown_labels = excerpt(&format!("{labels:?}"));
            if labels.len() != choices.len() {
                return refused(
                    &causes::LABELS_MISALIGNED,
                    vec![
                        ("labels", labels.len().to_string()),
                        ("choices", choices.len().to_string()),
                        ("shown_labels", shown_labels),
                        ("shown_choices", shown_choices),
                    ],
                );
            }
            let Some(named) = answer.as_str().map(str::trim) else {
                return refused(
                    &causes::ANSWER_LABEL_NOT_TEXT,
                    vec![
                        ("pointer", fields.answer.clone()),
                        ("found", shape(Some(answer))),
                        ("labels", shown_labels),
                    ],
                );
            };
            match labels.iter().position(|label| *label == named) {
                Some(position) => position,
                None => {
                    return refused(
                        &causes::ANSWER_LABEL_UNKNOWN,
                        vec![("answer", format!("{named:?}")), ("labels", shown_labels)],
                    );
                }
            }
        }
        AnswerForm::Text => {
            let Some(named) = answer.as_str().map(str::trim) else {
                return refused(
                    &causes::ANSWER_TEXT_NOT_TEXT,
                    vec![
                        ("pointer", fields.answer.clone()),
                        ("found", shape(Some(answer))),
                        ("choices", shown_choices),
                    ],
                );
            };
            match choices.iter().position(|choice| *choice == named) {
                Some(position) => position,
                None => {
                    return refused(
                        &causes::ANSWER_TEXT_UNKNOWN,
                        vec![
                            ("answer", excerpt(&format!("{named:?}"))),
                            ("choices", shown_choices),
                        ],
                    );
                }
            }
        }
    };
    Ok(Choice {
        question,
        choices,
        correct,
    })
}

mod index;

use index::index_of;

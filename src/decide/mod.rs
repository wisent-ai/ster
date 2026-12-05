//! decide — typed decisions from a local model, read rather than generated.
//!
//! A language model asked a question writes an answer one token at a time,
//! and everything that makes generated text hard for software to depend on —
//! the parsing, the refusals, the invented option, the missing confidence —
//! comes from that. A decision does not need any of it. When the options are
//! fixed in advance, the whole answer is already in the distribution the
//! model holds at one position: show it the state, the question and the
//! options under letters, and read how much mass it puts on each letter.
//! That is one forward pass with no sampling, it cannot produce an option
//! that was not offered, and it comes with a probability for every option.
//!
//! Two things make the number honest rather than merely available. The
//! options are shown in every cyclic order and the probabilities averaged,
//! because a model prefers some letters regardless of what they label. And
//! the logits can be divided by a temperature fitted on labelled decisions
//! (`ster calibrate`), so that `0.9` means right nine times in ten.
//!
//! The request and answer shapes are TypeSafe's System One shapes, so a
//! workflow written against that API runs against a local checkpoint here.

use std::collections::BTreeMap;

use wisent_errors::Fallible as Result;

use crate::{
    Runtime,
    failures::{decide::BINS_NONE, refuse},
    workflow,
};

mod answer;
mod calibration;
#[path = "kept/examples.rs"]
mod examples;
mod pipeline;
mod prompt;
mod request;
#[path = "kept/rows.rs"]
mod rows;

pub use answer::{Answer, Explanation, Order, QuestionLogits, Response, Usage};
pub use calibration::{Calibration, Labelled, Metrics, RAW_TEMPERATURE};
pub use examples::{Example, ExampleSet};
pub use pipeline::{
    Benchmark, BenchmarkOptions, FetchColumns, FetchOptions, FetchReport, ImportReport, Latency,
    QuestionRow, Reading, Schema, SteeredReport, SynthesizeOptions, SynthesizeReport, TypeMetrics,
    benchmark, check_holdout, check_question, fetch, import_jsonl, split, synthesize,
};
pub use request::{MAX_OPTIONS, NoulCriteria, Question, ROLE as REQUEST_ROLE, Request};
pub use rows::{Row, Steered, Steering, render_rows};

use rows::question_logits;

/// How a decision run reads the model.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Option orders per question: `0` for every cyclic shift.
    pub permutations: usize,
    /// What the answer-letter logits are divided by before the softmax.
    pub temperature: f64,
    /// Whether the response carries per-order detail for every question.
    pub explain: bool,
}

/// Answer every question in `request`, with `steering` added to the model's
/// residual stream when given.
pub fn decide(
    runtime: &Runtime,
    request: &Request,
    options: Options,
    calibration: Option<&str>,
    steering: Option<&Steering>,
) -> Result<Response> {
    request.validate()?;
    let plan = steering.map(|steering| &steering.plan);
    let steered = match steering {
        Some(steering) => steering.vectors.clone(),
        None => Vec::new(),
    };
    let (logits, usage) = question_logits(runtime, request, options, plan)?;
    let explain = options.explain.then(|| {
        request
            .questions
            .iter()
            .zip(&logits)
            .map(|((id, question), logits)| {
                (id.clone(), Explanation::new(question.options(), logits))
            })
            .collect()
    });
    let answers = request
        .questions
        .iter()
        .zip(logits)
        .map(|((id, question), logits)| {
            let probabilities = logits.probabilities(options.temperature);
            (
                id.clone(),
                Answer::from_probabilities(question, probabilities),
            )
        })
        .collect();
    Ok(Response {
        model: runtime.model_id.clone(),
        revision: runtime.revision.clone(),
        chat_template: runtime.chat_status().label(),
        precision: runtime.precision().name(),
        temperature: options.temperature,
        calibration: calibration.map(str::to_owned),
        permutations: options.permutations,
        answers,
        explain,
        steering: steered,
        usage,
    })
}

/// Refuses a confidence-bin count that measures nothing, before a model loads.
pub fn check_bins(ece_bins: usize) -> Result<()> {
    if ece_bins == 0 {
        return Err(refuse(&BINS_NONE, &[("bins", &ece_bins.to_string())]));
    }
    Ok(())
}

/// Fit a temperature on `examples` and report how the probabilities matched
/// the labels before and after.
///
/// The report also carries a control: the same questions judged against a
/// wrong state — for each example, the nearest later example whose answer to
/// the same question differs, so the control state contradicts the label
/// wherever the set allows it. A model that reads the state scores its labels
/// far better on the real pairing than on that one; a model that answers
/// from the options and the letters alone scores the same on both, and no
/// temperature can make that honest. One example gives nothing to pair
/// against, so the control is absent below two.
pub fn calibrate(
    runtime: &Runtime,
    examples: &ExampleSet,
    options: Options,
    ece_bins: usize,
) -> Result<Calibration> {
    check_bins(ece_bins)?;
    examples.validate()?;
    let count = examples.examples.len();
    let mut labelled = Vec::new();
    let mut shuffled = Vec::new();
    for (index, example) in examples.examples.iter().enumerate() {
        let number = index + 1;
        workflow::progress(format!("reading example {number} of {count}"));
        labelled.extend(labelled_logits(runtime, example, &example.request, options)?);
        if count > 1 {
            for (id, question) in &example.request.questions {
                let Some(answer) = example.answers.get(id) else {
                    continue;
                };
                // The control shows another example's state with that
                // example's own images: the images are part of the state.
                let other = &control_example(examples, index, id).request;
                let one = Example {
                    request: Request {
                        state: other.state.clone(),
                        model: None,
                        questions: BTreeMap::from([(id.clone(), question.clone())]),
                        images: other.images.clone(),
                    },
                    answers: BTreeMap::from([(id.clone(), answer.clone())]),
                };
                shuffled.extend(labelled_logits(runtime, &one, &one.request, options)?);
            }
        }
    }
    let temperature = calibration::fit_temperature(&labelled);
    let before = calibration::metrics(&labelled, RAW_TEMPERATURE, ece_bins);
    let after = calibration::metrics(&labelled, temperature, ece_bins);
    let control = (count > 1).then(|| calibration::metrics(&shuffled, temperature, ece_bins));
    workflow::progress(format!(
        "fitted temperature {temperature:.4} over {} labelled questions: nll {:.4} -> {:.4}, ece {:.4} -> {:.4}, accuracy {:.4}{}",
        labelled.len(),
        before.nll,
        after.nll,
        before.ece,
        after.ece,
        after.accuracy,
        match &control {
            Some(control) => format!(" against {:.4} on shuffled states", control.accuracy),
            None => "; one example has no other state to shuffle in, so no control".to_owned(),
        }
    ));
    Ok(Calibration {
        schema: calibration::SCHEMA.to_owned(),
        model: runtime.model_id.clone(),
        revision: runtime.revision.clone(),
        chat_template: runtime.chat_status().label().to_owned(),
        precision: runtime.precision().name().to_owned(),
        temperature,
        examples: count,
        questions: labelled.len(),
        before,
        after,
        control,
    })
}

/// The logits of every labelled question in `example`, judged against
/// `shown`'s state and images — its own, or another example's for the
/// control.
fn labelled_logits(
    runtime: &Runtime,
    example: &Example,
    shown: &Request,
    options: Options,
) -> Result<Vec<Labelled>> {
    let request = Request {
        state: shown.state.clone(),
        model: None,
        questions: example.request.questions.clone(),
        images: shown.images.clone(),
    };
    // A temperature is fitted on the model as it is: nothing is steered.
    let (logits, _) = question_logits(runtime, &request, options, None)?;
    Ok(request
        .questions
        .iter()
        .zip(logits)
        .filter_map(|((id, question), logits)| {
            let answer = example.answers.get(id)?;
            // `examples.validate()` in `calibrate`, the one caller, refused
            // every label that names no option, so none is skipped here.
            let truth = question.truth_index(answer)?;
            Some(Labelled { logits, truth })
        })
        .collect())
}

/// The state the control judges example `index`'s question `id` against:
/// the nearest later example, cyclically, whose answer to `id` differs from
/// this one's, or the next example when none differs.
///
/// Chosen this way rather than "the next example" because sets arrive in
/// label runs — a classification dataset's first hundred rows may all share
/// one class — and a control paired with a same-label state measures nothing.
pub fn control_state<'a>(set: &'a ExampleSet, index: usize, id: &str) -> &'a dane::Value {
    &control_example(set, index, id).request.state
}

/// The example whose state, and images, [`control_state`] picks.
pub fn control_example<'a>(set: &'a ExampleSet, index: usize, id: &str) -> &'a Example {
    let count = set.examples.len();
    let own = set.examples[index].answers.get(id);
    let differing = (1..count)
        .map(|step| &set.examples[(index + step) % count])
        .find(|other| {
            other
                .answers
                .get(id)
                .is_some_and(|answer| Some(answer) != own)
        });
    match differing {
        Some(other) => other,
        None => &set.examples[(index + 1) % count],
    }
}

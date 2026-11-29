//! Turning a decision request into the token sequences the model reads, and
//! reading the answer-letter logits back from one pass over them.

use std::{collections::BTreeMap, path::PathBuf};

use wisent_errors::Fallible as Result;
use dane::ToData;

use super::{
    Options,
    answer::{self, QuestionLogits, Usage},
    prompt,
    request::Request,
};
use crate::{
    Runtime,
    failures::{
        decide::{LETTER_OUTSIDE, QUESTION_TOO_LONG},
        refuse,
    },
    model::SteeringPlan,
    runtime::{Reach, Steering as Requested, StrengthSpec},
    workflow,
};

/// One steering artifact a decision run reads the model under, as the
/// documents it writes record it: added at a strength (one number, or one
/// per layer), or written out of the residual stream.
#[derive(Debug, Clone, ToData)]
pub struct Steered {
    /// The artifact's path, as the caller named it.
    pub vector: String,
    pub trait_name: String,
    /// The strength every layer it carries is added at; `None` for a
    /// per-layer strength or an ablated artifact.
    pub strength: Option<f64>,
    /// The strength of each layer named, keyed by layer; `None` unless the
    /// strength was given per layer.
    pub layer_strengths: Option<BTreeMap<String, f64>>,
    /// `layers` when the artifact's directions are written out at their
    /// own layers, `everywhere` when its one direction is written out at
    /// every layer; `None` for an artifact that is added.
    pub ablated: Option<String>,
}

/// The steering artifacts a decision run adds to or writes out of the
/// residual stream, and the one plan they make: what `ster generate --vector
/// --strength --ablate` does while sampling, done here at every position of
/// every question's rows.
#[derive(Debug, Clone)]
pub struct Steering {
    pub plan: SteeringPlan,
    pub vectors: Vec<Steered>,
}

impl Steering {
    /// The steering `requested` makes on `runtime`, each added artifact
    /// named by the path at its place in `paths` and each ablated one by its
    /// place in `ablated_paths`; `None` when nothing is added or written
    /// out. Every artifact passes the checks `ster generate` applies
    /// (`Runtime::steering_plan_composed`).
    pub fn new(
        runtime: &Runtime,
        paths: &[PathBuf],
        ablated_paths: &[PathBuf],
        requested: &Requested,
    ) -> Result<Option<Self>> {
        let Some(plan) = runtime.steering_plan_composed(requested)? else {
            return Ok(None);
        };
        let added = paths
            .iter()
            .zip(&requested.parts)
            .map(|(path, (artifact, strength))| {
                let (strength, layer_strengths) = match strength {
                    StrengthSpec::Uniform(strength) => (Some(*strength), None),
                    StrengthSpec::PerLayer(layers) => (
                        None,
                        Some(layers.iter().map(|(layer, value)| (layer.to_string(), *value)).collect()),
                    ),
                };
                Steered {
                    vector: path.display().to_string(),
                    trait_name: artifact.trait_name.clone(),
                    strength,
                    layer_strengths,
                    ablated: None,
                }
            });
        let ablated = ablated_paths
            .iter()
            .zip(&requested.ablations)
            .map(|(path, (artifact, reach))| Steered {
                vector: path.display().to_string(),
                trait_name: artifact.trait_name.clone(),
                strength: None,
                layer_strengths: None,
                ablated: Some(
                    match reach {
                        Reach::Layers => "layers",
                        Reach::Everywhere => "everywhere",
                    }
                    .to_owned(),
                ),
            });
        Ok(Some(Self {
            plan,
            vectors: added.chain(ablated).collect(),
        }))
    }
}

/// One sequence the model reads: which question, which option order, and the
/// tokens.
pub struct Row {
    pub question: usize,
    pub order: Vec<usize>,
    pub ids: Vec<u32>,
}

/// Every rendering of every question in `request`, tokenized, plus the token
/// ids each answer letter position may be spelled with. This is the one
/// place a decision prompt is turned into tokens, for reading and for
/// training alike, so the two cannot drift apart. The request's images take
/// their image tokens before every rendering.
///
/// The request is checked first, so a question with more options than there
/// are letters is refused as `options-too-many` here too, and every question
/// renders to at least one row.
pub fn render_rows(
    runtime: &Runtime,
    request: &Request,
    permutations: usize,
) -> Result<(Vec<Row>, BTreeMap<usize, Vec<u32>>)> {
    request.validate()?;
    let mut rows = Vec::new();
    let mut labels: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for (index, (id, question)) in request.questions.iter().enumerate() {
        let texts = question.options();
        for (position, label) in prompt::LABELS.iter().enumerate().take(texts.len()) {
            if let std::collections::btree_map::Entry::Vacant(slot) = labels.entry(position) {
                slot.insert(runtime.label_tokens(label)?);
            }
        }
        for order in prompt::orders(texts.len(), permutations) {
            let text = prompt::render(request, question, &texts, &order);
            let ids = runtime.encode_prompt(&text)?;
            let ids = match request.images.len() {
                0 => ids,
                count => runtime.place_images(ids, count)?.0,
            };
            let context_length = runtime.context_length()?;
            if ids.len() > context_length {
                return Err(refuse(
                    &QUESTION_TOO_LONG,
                    &[
                        ("id", id),
                        ("tokens", &ids.len().to_string()),
                        ("context", &context_length.to_string()),
                    ],
                ));
            }
            rows.push(Row {
                question: index,
                order,
                ids,
            });
        }
    }
    Ok((rows, labels))
}

/// The answer-letter logits of every question in `request`, in canonical
/// option order, plus what it cost.
///
/// The rows all begin with the same text — the header and the state — so the
/// longest run of tokens they share goes through the model once, and each row
/// then costs only what comes after it: its question, its options, and the
/// answer prompt. The shared run is found on the tokens rather than the text,
/// because a tokenizer may merge across the point where the texts diverge
/// and a prefix cut by characters could then end mid-token.
///
/// `steering`, when given, is added to the residual stream of every one of
/// those passes, the shared run's and each row's; `None` reads the model as
/// it is.
pub(super) fn question_logits(
    runtime: &Runtime,
    request: &Request,
    options: Options,
    steering: Option<&SteeringPlan>,
) -> Result<(Vec<QuestionLogits>, Usage)> {
    let (rows, labels) = render_rows(runtime, request, options.permutations)?;
    // `render_rows` checked the request: at least one question, each shown
    // in at least one order, so there is a first row.
    let first: &[u32] = &rows.first().expect("render_rows refuses a request that renders no row").ids;
    let shared = shared_prefix(first, &rows);
    let suffixes: Vec<&[u32]> = rows.iter().map(|row| &row.ids[shared..]).collect();
    let mut usage = Usage::for_passes(usize::from(shared > 0) + rows.len());
    usage.input_tokens = shared + suffixes.iter().map(|suffix| suffix.len()).sum::<usize>();
    workflow::progress(format!(
        "reading the state once ({shared} tokens), then {} question renderings ({} tokens between them)",
        rows.len(),
        usage.input_tokens - shared
    ));
    // Every rendering opens with the same image tokens, so they sit in the
    // shared run, and only its pass reads the images.
    let distributions = if request.images.is_empty() {
        runtime.next_token_logits_after(&first[..shared], &suffixes, steering)?
    } else {
        let pixels = runtime.image_pixels(&request.images)?;
        let images = runtime.image_features(&pixels.iter().collect::<Vec<_>>())?;
        runtime.next_token_logits_after_images(&first[..shared], &suffixes, steering, images)?
    };
    let mut logits: Vec<QuestionLogits> = request
        .questions
        .iter()
        .map(|_| QuestionLogits::default())
        .collect();
    for (row, vocabulary) in rows.iter().zip(distributions) {
        // Letter `position` shows option `order[position]`; its logit is kept
        // at that option's place, so a row reads in canonical option order.
        // `labels` holds the spellings of every position below the largest
        // option count, so the range yields one entry per letter shown.
        let mut canonical: Vec<f32> = vec![Default::default(); row.order.len()];
        let shown = row
            .order
            .iter()
            .zip(prompt::LABELS)
            .zip(labels.range(..row.order.len()));
        for ((&option, label), (_, spellings)) in shown {
            let mut scores = Vec::with_capacity(spellings.len());
            for &token in spellings {
                let Some(&score) = vocabulary.get(token as usize) else {
                    return Err(refuse(
                        &LETTER_OUTSIDE,
                        &[
                            ("letter", label),
                            ("token", &token.to_string()),
                            ("vocabulary", &vocabulary.len().to_string()),
                        ],
                    ));
                };
                scores.push(score);
            }
            if let Some(slot) = canonical.get_mut(option) {
                *slot = answer::log_sum_exp(scores.into_iter());
            }
        }
        if let Some(question) = logits.get_mut(row.question) {
            question.rows.push(canonical);
            question.orders.push(row.order.clone());
        }
    }
    Ok((logits, usage))
}

/// How many leading tokens every row has in common with `first`, short of
/// any row's whole length: each row must keep at least one token of its own,
/// because the position read is the last one and it has to be the row's, not
/// the prefix's.
fn shared_prefix(first: &[u32], rows: &[Row]) -> usize {
    let mut shared = first.len().saturating_sub(1);
    for row in rows {
        let common = row
            .ids
            .iter()
            .zip(first)
            .take_while(|(a, b)| a == b)
            .count();
        shared = shared.min(common).min(row.ids.len().saturating_sub(1));
    }
    shared
}

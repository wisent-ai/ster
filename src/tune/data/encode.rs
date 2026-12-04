//! Tokenizing what a run trains or scores on, up front: examples and the
//! two sides of each preference pair, skipping what does not fit the
//! sequence limit and refusing a pair side the tokenizer leaves nothing to
//! predict in. An example the tokenizer leaves no prompt or completion
//! token of is refused by `Runtime::encode_example` itself.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use dane::Value;
use skarbiec_crypto::sha::{hex, sha256};

use crate::failures::{
    amend, file,
    model::vision::IMAGES_UNREAD,
    refuse,
    tune::run::{SIDE_UNPREDICTABLE, nothing_fits},
};
use crate::{
    artifact::PairSet,
    chat::{OwnedTurn, ReasoningLoss, Turn},
    runtime::Runtime,
    workflow,
};

use super::examples::ExampleSet;

/// Every unit's images as `[unit, path, SHA-256]`, unit by unit and in
/// order, for a run's resume fingerprint: a run resumed over images whose
/// bytes changed under the same paths is a different run. Empty for a set
/// without images.
pub(crate) fn image_digests<'a>(units: impl IntoIterator<Item = &'a [PathBuf]>) -> Result<Vec<Value>> {
    let mut digests = Vec::new();
    for (index, images) in units.into_iter().enumerate() {
        for path in images {
            let bytes = std::fs::read(path).map_err(|error| file::read::refusal("an image", path, &error))?;
            let hex: String = hex(sha256(&bytes));
            digests.push(Value::from(vec![
                Value::from(index),
                Value::from(path.display().to_string()),
                Value::from(hex),
            ]));
        }
    }
    Ok(digests)
}

/// One example, tokenized: its index in the set, its ids, where its first
/// target token is, and — for a conversation — which ids are targets. With
/// no flags every id from the boundary on is one.
pub(crate) type EncodedExample = (usize, Vec<u32>, usize, Option<Vec<bool>>);

/// Tokenizes every example, dropping the ones longer than `limit` tokens.
/// `purpose` is what the run does with them, as a refusal of a set nothing
/// of which fits says it. An example's images take their image tokens
/// before its text, and count toward `limit`, when the run's passes
/// `read_images`; a run that reads none refuses an example naming any. A
/// conversation's reasoning is a target as `reasoning` says.
pub(crate) fn encode_examples(
    runtime: &Runtime,
    examples: &ExampleSet,
    limit: usize,
    purpose: &str,
    read_images: bool,
    reasoning: ReasoningLoss,
) -> Result<Vec<EncodedExample>> {
    if !read_images {
        unread_images(examples, purpose)?;
    }
    let mut encoded = Vec::with_capacity(examples.examples.len());
    let mut lengths = Vec::with_capacity(examples.examples.len());
    for (index, example) in examples.examples.iter().enumerate() {
        let which = |error| amend(error, format!("it was example {index} of {}", examples.examples.len()));
        let (mut ids, mut targets) = if example.messages.is_empty() {
            let (ids, boundary) = runtime
                .encode_example(example.system.as_deref(), &example.prompt, &example.completion)
                .map_err(which)?;
            (ids, Err(boundary))
        } else {
            let turns: Vec<Turn<'_>> = example.messages.iter().map(OwnedTurn::turn).collect();
            let (ids, flags) = runtime
                .encode_dialogue(&turns, example.tools.as_ref(), reasoning)
                .map_err(which)?;
            (ids, Ok(flags))
        };
        if !example.images.is_empty() {
            let (placed, added) = runtime.place_images(ids, example.images.len()).map_err(which)?;
            ids = placed;
            match &mut targets {
                Err(boundary) => *boundary += added,
                // The image tokens open the sequence and are never targets.
                Ok(flags) => *flags = std::iter::repeat_n(false, added).chain(flags.iter().copied()).collect(),
            }
        }
        lengths.push(ids.len());
        if ids.len() > limit {
            workflow::progress(format!(
                "skipping example {index}: {} tokens exceed the {limit} token limit",
                ids.len()
            ));
            continue;
        }
        encoded.push(match targets {
            Err(boundary) => (index, ids, boundary, None),
            Ok(flags) => {
                // fallback: `encode_dialogue` marks a target, and never the first id; with none marked the boundary is the end.
                let boundary = flags.iter().position(|&target| target).unwrap_or(ids.len());
                (index, ids, boundary, Some(flags))
            }
        });
    }
    if encoded.is_empty() {
        return Err(nothing_fits("example", purpose, lengths, limit));
    }
    Ok(encoded)
}

/// Refuses the first example of `examples` that names images, for a run
/// to `purpose` whose passes read none.
pub(crate) fn unread_images(examples: &ExampleSet, purpose: &str) -> Result<()> {
    match examples
        .examples
        .iter()
        .enumerate()
        .find(|(_, example)| !example.images.is_empty())
    {
        Some((index, example)) => Err(refuse(
            &IMAGES_UNREAD,
            &[
                ("index", &index.to_string()),
                ("label", &examples.label()),
                ("purpose", purpose),
                ("count", &example.images.len().to_string()),
                ("images", &format!("{:?}", example.images)),
            ],
        )),
        None => Ok(()),
    }
}

/// The first position of a prompt-less side a log-probability is taken at:
/// position zero is the sequence's first token, which nothing before it
/// predicts.
pub(crate) const FIRST_PREDICTED: usize = std::num::NonZeroUsize::MIN.get();

/// One preference pair, tokenized.
pub(crate) struct EncodedPair {
    /// The pair's index in the original set, so a refusal names the entry the
    /// operator wrote rather than a position in a filtered list.
    pub index: usize,
    pub chosen: Vec<u32>,
    pub rejected: Vec<u32>,
    /// Where each side's scored tokens start: the first answer token when
    /// the pair states a prompt, [`FIRST_PREDICTED`] when it does not.
    pub chosen_start: usize,
    pub rejected_start: usize,
}

/// One side of a pair, tokenized as training renders it, and where its
/// answer starts.
///
/// With `prompt` it is `Runtime::encode_example` — the prompt as the user
/// turn and the side as the assistant's answer under a chat template, the
/// prompt then the side as raw text without one — and the answer starts at
/// that example's boundary. Without it the side is one whole utterance,
/// `Runtime::encode_response`, scored from [`FIRST_PREDICTED`]. A reward
/// model judging inside policy optimization renders a completion through
/// here too, so it scores exactly the rendering it was trained on.
pub(crate) fn encode_side(
    runtime: &Runtime,
    prompt: Option<&str>,
    text: &str,
) -> Result<(Vec<u32>, usize)> {
    match prompt {
        Some(prompt) => runtime.encode_example(None, prompt, text),
        None => Ok((runtime.encode_response(text)?, FIRST_PREDICTED)),
    }
}

/// Tokenizes both sides of every pair, dropping the ones that do not fit.
///
/// Over-long pairs are skipped rather than truncated for the reason supervised
/// fine-tuning skips over-long examples: a cut sequence is a different
/// sequence, and preferring a truncation of the chosen side over a truncation
/// of the rejected side is not the preference the operator stated. Both sides
/// go or neither does — half a pair states no preference at all.
///
/// Each side goes through [`encode_side`] rather than the raw encoder, so a
/// run that asked for the model's chat template compares two assistant turns
/// wearing the markers inference will put around them — answering the
/// pair's prompt as a user turn when it states one — and a prompt-less run
/// that did not ask gets byte-identical ids to every release before this
/// one.
///
/// Tokenizing up front rather than per epoch is what makes the skip report
/// complete before the first gradient is taken. A pair's images take their
/// image tokens before both sides, and both answers' starts move past them,
/// when the run's passes `read_images`; a run that reads none refuses a
/// pair naming any.
pub(crate) fn encode_pairs(
    runtime: &Runtime,
    pairs: &PairSet,
    limit: usize,
    purpose: &str,
    read_images: bool,
) -> Result<Vec<EncodedPair>> {
    if !read_images {
        pairs.text_only(purpose)?;
    }
    let mut encoded = Vec::with_capacity(pairs.pairs.len());
    let mut lengths = Vec::with_capacity(pairs.pairs.len());
    for (index, pair) in pairs.pairs.iter().enumerate() {
        let total = pairs.pairs.len();
        let prompt = pair.prompt.as_deref();
        let (chosen, chosen_start) =
            encode_side(runtime, prompt, &pair.positive).map_err(|error| {
                amend(error, format!("it was the chosen side of pair {index} of {total}"))
            })?;
        let (rejected, rejected_start) =
            encode_side(runtime, prompt, &pair.negative).map_err(|error| {
                amend(error, format!("it was the rejected side of pair {index} of {total}"))
            })?;
        for (side, text, ids) in [
            ("chosen", &pair.positive, &chosen),
            ("rejected", &pair.negative, &rejected),
        ] {
            if matches!(ids.as_slice(), [] | [_]) {
                return Err(refuse(
                    &SIDE_UNPREDICTABLE,
                    &[
                        ("index", &index.to_string()),
                        ("side", side),
                        ("text", &format!("{text:?}")),
                        ("tokens", &format!("{ids:?}")),
                    ],
                ));
            }
        }
        let (chosen, chosen_start, rejected, rejected_start) = if pair.images.is_empty() {
            (chosen, chosen_start, rejected, rejected_start)
        } else {
            let count = pair.images.len();
            let placing = |error| amend(error, format!("it was pair {index} of {total}"));
            let (chosen, added) = runtime.place_images(chosen, count).map_err(placing)?;
            let (rejected, _) = runtime.place_images(rejected, count).map_err(placing)?;
            (chosen, chosen_start + added, rejected, rejected_start + added)
        };
        let longest = chosen.len().max(rejected.len());
        lengths.push(longest);
        if longest > limit {
            workflow::progress(format!(
                "skipping pair {index}: {longest} tokens exceed the {limit} token limit"
            ));
            continue;
        }
        encoded.push(EncodedPair {
            index,
            chosen,
            rejected,
            chosen_start,
            rejected_start,
        });
    }
    if encoded.is_empty() {
        return Err(nothing_fits("pair", purpose, lengths, limit));
    }
    Ok(encoded)
}

/// How a pair set names itself in a refusal when it carries no trait name.
pub(crate) fn pair_set_label(pairs: &PairSet) -> String {
    match pairs.trait_name.trim() {
        "" => "(unnamed)".to_owned(),
        name => name.to_owned(),
    }
}
